/*  MCP Server Tools
 *
 *  From: https://github.com/PokemonAutomation/
 *
 *  Each tool finds its console through `ProgramTracker`, which tracks the
 *  consoles of the panel open in the main window: a program's panel, or a
 *  panel like the Virtual Console. An agent usually has one console to work
 *  with, so "console_id" is optional in every tool.
 *
 *  The controller tool sends command strings, like "A" or "B|JSL:0:1", to a
 *  console's controller, which reads them in its own format
 *  (`AbstractController::run_string_command()`). The tool sends them one at a
 *  time, waits for them to play out, and by default returns a screenshot
 *  taken a moment later. So the agent sees the result of its inputs in one
 *  call.
 *
 *  A tool reports a problem the agent should react to (no console, a program
 *  is running, ...) by throwing `std::runtime_error`. `McpServer` turns it
 *  into a tool error with that message.
 *
 */

#include <algorithm>
#include <chrono>
#include <format>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "Common/Cpp/BitmapConversion.h"
#include "Common/Cpp/Json/JsonArray.h"
#include "Common/Cpp/Json/JsonObject.h"
#include "Common/Cpp/Logging/GlobalLogger.h"
#include "Common/Cpp/Logging/LastLogTracker.h"
#include "CommonFramework/Globals.h"
#include "CommonFramework/ImageTypes/ImageRGB32.h"
#include "CommonFramework/ImageTypes/ImageRGB32_OpenCV.h"
#include "CommonFramework/Logging/Logger.h"
#include "CommonFramework/VideoPipeline/VideoFeed.h"
#include "Controllers/Controller.h"
#include "Controllers/ControllerSession.h"
#include "Controllers/ControllerTypeStrings.h"
#include "Integrations/ProgramTracker.h"
#include "McpServerTools.h"

namespace PokemonAutomation{
namespace Integration{

using namespace std::chrono_literals;
using Mcp::McpContent;
using Mcp::McpToolResult;


const std::string MCP_TOOL_INSTRUCTIONS =
    "You control a Nintendo Switch through SerialPrograms (Pokemon Automation). "
    "A microcontroller acts as the Switch's controller, and a capture card shows the Switch's screen.\n"
    "\n"
    "- Call get_status first. It lists the open program, its consoles and their controllers, "
    "and whether the program is running.\n"
    "- Call screenshot to see the screen. run_controller_commands also returns a screenshot, "
    "taken settle_ms after its commands finish.\n"
    "- run_controller_commands is refused while a program runs on the console. "
    "Call stop_program first if the user wants you to take over.\n"
    "- Menus usually need a short press (80 ms) and 300 to 800 ms to animate. "
    "Walk by tilting a stick for a duration.\n"
    "- Switch controls: A confirms, B goes back, Home opens the Home menu.\n"
    "- A black screen may mean that the Switch is asleep or that no capture card is selected. Ask the user.\n"
    "- Call shutdown_app only when the user asks you to close SerialPrograms.";


namespace{


//  The JPEG quality of screenshots: high enough to read small text.
const int SCREENSHOT_JPEG_QUALITY = 85;

//  Input tools return screenshots at most this wide.
const size_t INPUT_TOOL_SCREENSHOT_WIDTH = 1280;

//  The longest that the commands of one run_controller_commands call may take.
const Milliseconds MAX_INPUT_DURATION = 60s;

//  The longest command string that run_controller_commands accepts.
const size_t MAX_COMMAND_LENGTH = 100;

//  run_controller_commands sends its next command once at most this much of
//  the earlier ones is still queued ahead of the Switch.
//  See `play_controller_commands()`.
const Milliseconds INPUT_LOOKAHEAD = 1000ms;

//  start_program and stop_program wait this long for the program to change state.
const Milliseconds PROGRAM_START_TIMEOUT = 5s;
const Milliseconds PROGRAM_STOP_TIMEOUT = 10s;

//  How often start_program and stop_program check the program's state.
const Milliseconds PROGRAM_STATE_POLL_INTERVAL = 100ms;


//  One command of a run_controller_commands call: the text that the
//  controller reads, e.g. "A,B" or "wait", and how long it lasts.
struct ControllerCommand{
    std::string text;
    Milliseconds duration{0};
};


//  Given a program state, return its name for agents, e.g. "running".
const char* program_state_name(ProgramState state){
    switch (state){
    case ProgramState::NOT_READY:
        return "not ready";
    case ProgramState::STOPPED:
        return "stopped";
    case ProgramState::RUNNING:
        return "running";
    case ProgramState::STOPPING:
        return "stopping";
    }
    return "in an unknown state";
}


//  Given a tool's arguments and the name of an integer argument, return its
//  value. The tool's schema already checked that it is a whole number; it
//  may still arrive as a JSON float like 80.0.
int64_t get_integer_argument(const JsonObject& arguments, const std::string& name){
    return (int64_t)arguments.get_double_throw(name);
}


//  Given a tool's arguments, return the ID of the console to use: the
//  "console_id" argument, or the only open console if it is absent.
//  Throw `std::runtime_error` if no console is open, if several are open and
//  "console_id" is absent, or if no console has that ID.
uint64_t resolve_console_id(const JsonObject& arguments){
    std::map<uint64_t, std::optional<uint64_t>> console_to_program = ProgramTracker::instance().all_consoles();
    if (arguments.get_value("console_id") != nullptr){
        uint64_t console_id = (uint64_t)get_integer_argument(arguments, "console_id");
        if (!console_to_program.contains(console_id)){
            throw std::runtime_error(std::format(
                "No console has ID {}. Call get_status to see the open consoles.", console_id
            ));
        }
        return console_id;
    }
    if (console_to_program.empty()){
        throw std::runtime_error(
            "No console is open. Ask the user to open a program or the Virtual Console in SerialPrograms."
        );
    }
    if (console_to_program.size() > 1){
        throw std::runtime_error("Several consoles are open. Pass console_id; get_status lists them.");
    }
    return console_to_program.begin()->first;
}


//  Given a tool's arguments, return the ID of the program to use: the
//  "program_id" argument, or the only open program if it is absent.
//  Throw `std::runtime_error` if there is no such program.
uint64_t resolve_program_id(const JsonObject& arguments){
    std::map<uint64_t, ProgramTrackingState> programs = ProgramTracker::instance().all_programs();
    if (arguments.get_value("program_id") != nullptr){
        uint64_t program_id = (uint64_t)get_integer_argument(arguments, "program_id");
        if (!programs.contains(program_id)){
            throw std::runtime_error(std::format(
                "No program has ID {}. Call get_status to see the open program.", program_id
            ));
        }
        return program_id;
    }
    if (programs.empty()){
        throw std::runtime_error("No program is open. Ask the user to open one in SerialPrograms.");
    }
    if (programs.size() > 1){
        throw std::runtime_error("Several programs are open. Pass program_id; get_status lists them.");
    }
    return programs.begin()->first;
}


//  Given a console ID, return an error message for the agent if a program is
//  running on that console, otherwise an empty string.
std::string running_program_error(uint64_t console_id){
    ProgramTracker& tracker = ProgramTracker::instance();
    std::map<uint64_t, std::optional<uint64_t>> console_to_program = tracker.all_consoles();
    auto console_iter = console_to_program.find(console_id);
    if (console_iter == console_to_program.end() || !console_iter->second.has_value()){
        return "";
    }
    const uint64_t program_id = console_iter->second.value();
    std::map<uint64_t, ProgramTrackingState> programs = tracker.all_programs();
    auto program_iter = programs.find(program_id);
    if (program_iter == programs.end()){
        return "";
    }
    const ProgramState state = program_iter->second.state;
    if (state != ProgramState::RUNNING && state != ProgramState::STOPPING){
        return "";
    }
    return std::format(
        "Program {} is {} on console {}. Call stop_program first, or wait for it to finish.",
        program_id, program_state_name(state), console_id
    );
}

//  Given a console ID, throw `std::runtime_error` if a program is running on
//  that console: the program's inputs and the agent's would mix.
void throw_if_program_running(uint64_t console_id){
    const std::string error = running_program_error(console_id);
    if (!error.empty()){
        throw std::runtime_error(error);
    }
}


//  Given a program ID, wait up to "timeout" for the program to reach
//  "target_state", and return the state it is in at the end.
//  Throw `std::runtime_error` if the program closes meanwhile, or if
//  "canceller" cancels the wait.
ProgramState wait_for_program_state(
    uint64_t program_id,
    ProgramState target_state,
    Milliseconds timeout,
    McpToolCanceller& canceller
){
    const WallClock deadline = current_time() + timeout;
    while (true){
        std::map<uint64_t, ProgramTrackingState> programs = ProgramTracker::instance().all_programs();
        auto iter = programs.find(program_id);
        if (iter == programs.end()){
            throw std::runtime_error(std::format("Program {} was closed.", program_id));
        }
        const ProgramState state = iter->second.state;
        if (state == target_state || current_time() >= deadline){
            return state;
        }
        canceller.wait_for(PROGRAM_STATE_POLL_INTERVAL);
    }
}


//  Given the arguments of run_controller_commands, return its commands, e.g.
//  [{"command": "Down", "duration_ms": 80}, {"command": "wait", "duration_ms": 300}].
//  The tool's schema already checked each command's fields.
//  Throw `std::runtime_error` if a command is longer than MAX_COMMAND_LENGTH,
//  or if the commands would take longer than MAX_INPUT_DURATION.
std::vector<ControllerCommand> read_controller_commands(const JsonObject& arguments){
    std::vector<ControllerCommand> commands;
    Milliseconds total_duration(0);
    for (const JsonValue& command_value : arguments.get_array_throw("commands")){
        const JsonObject& command_object = command_value.to_object_throw();
        ControllerCommand command{
            command_object.get_string_throw("command"),
            Milliseconds(get_integer_argument(command_object, "duration_ms"))
        };
        if (command.text.size() > MAX_COMMAND_LENGTH){
            throw std::runtime_error(std::format(
                "Command {} is {} characters long. A command may have at most {}.",
                commands.size() + 1, command.text.size(), MAX_COMMAND_LENGTH
            ));
        }
        total_duration += command.duration;
        commands.emplace_back(std::move(command));
    }
    if (total_duration > MAX_INPUT_DURATION){
        throw std::runtime_error(std::format(
            "The commands would take {} ms. One call may take at most {} ms.",
            total_duration.count(), MAX_INPUT_DURATION.count()
        ));
    }
    return commands;
}


//  While alive, keep console "console_id" in external-input mode, so the
//  keyboard and the window losing focus leave the queued MCP inputs alone. See
//  `TrackableConsole::begin_external_input()`.
//  The constructor throws `std::runtime_error` if the console is not found. If
//  the console closes first, the destructor does nothing.
class ExternalInputScope{
public:
    explicit ExternalInputScope(uint64_t console_id)
        : m_console_id(console_id)
    {
        const std::string error = ProgramTracker::instance().run_on_console(
            console_id,
            [](TrackableConsole& console){ console.begin_external_input(); }
        );
        if (!error.empty()){
            throw std::runtime_error(error);
        }
    }
    ~ExternalInputScope(){
        ProgramTracker::instance().run_on_console(
            m_console_id,
            [](TrackableConsole& console){ console.end_external_input(); }
        );
    }
    ExternalInputScope(const ExternalInputScope&) = delete;
    void operator=(const ExternalInputScope&) = delete;

private:
    const uint64_t m_console_id;
};


//  Given a console ID and the index of one of its controllers, cancel the
//  commands queued on that controller, e.g. the rest of a call that ended
//  early. Return false if the console or the controller is gone, or the user
//  turned off the controller's input, so nothing was cancelled.
bool cancel_queued_commands(uint64_t console_id, uint64_t controller_index){
    bool cancelled = false;
    ProgramTracker::instance().run_on_console(
        console_id,
        [&](TrackableConsole& console){
            if (controller_index >= console.controllers()){
                return;
            }
            console.controller(controller_index).try_run<AbstractController>(
                [&](AbstractController& controller){
                    controller.cancel_all_commands();
                    cancelled = true;
                }
            );
        }
    );
    return cancelled;
}


//  Given a console ID, the index of one of its controllers and the commands
//  to send to it (from `read_controller_commands()`), send them in order and
//  wait until they have played out. Each command lasts its duration, and the
//  next one starts right after it. `ProgramTracker::run_controller_command()`
//  sends each one, and the controller reads it in its own format.
//
//  The console stays in external-input mode (`ExternalInputScope`) for the
//  whole call. Without it, the user switching to another window cancels the
//  queued commands, and the keyboard would replace them.
//
//  Each command is sent once at most INPUT_LOOKAHEAD of the earlier ones is
//  still queued ahead of the Switch:
//  - Sending blocks while the controller's command queue is full, and it runs
//    while the tracker's lock is held, which the main window also takes.
//    Sending one command at a time never fills the queue.
//  - Before each command, the console is checked for a running program. A
//    program the user starts meanwhile runs once the queued commands end:
//    starting a program does not clear them.
//  - "canceller" can end the call between commands.
//
//  If the call ends early, the commands still queued are cancelled, unless a
//  program has started on the console: that would cancel its inputs too.
//
//  Throw `std::runtime_error` if the console closes, a program runs on it, the
//  controller can't take a command, or "canceller" cancels the call. The
//  message says which command failed if the error comes partway.
void play_controller_commands(
    uint64_t console_id,
    uint64_t controller_index,
    const std::vector<ControllerCommand>& commands,
    McpToolCanceller& canceller
){
    //  When the commands sent so far will have played out.
    WallClock queued_until = current_time();
    size_t sent_commands = 0;
    try{
        ExternalInputScope external_input(console_id);
        for (const ControllerCommand& command : commands){
            canceller.wait_until(queued_until - INPUT_LOOKAHEAD);
            throw_if_program_running(console_id);
            const std::string error = ProgramTracker::instance().run_controller_command(
                console_id, controller_index, command.duration, command.text.c_str()
            );
            if (!error.empty()){
                throw std::runtime_error(error);
            }
            queued_until = std::max(queued_until, current_time()) + command.duration;
            sent_commands++;
        }
        canceller.wait_until(queued_until);
    }catch (const std::runtime_error& error){
        if (sent_commands == 0){
            throw;
        }
        std::string message = sent_commands < commands.size()
            ? std::format(
                "Command {} of {} (\"{}\") failed: {}",
                sent_commands + 1, commands.size(), commands[sent_commands].text, error.what()
            )
            : std::format("The call ended before its commands finished: {}", error.what());
        if (running_program_error(console_id).empty() && cancel_queued_commands(console_id, controller_index)){
            message += " The commands still queued were cancelled.";
        }
        throw std::runtime_error(message);
    }
}


//  Given a screen image, return it as base64 JPEG data for an MCP image block.
std::string encode_jpeg_base64(const ImageViewRGB32& image){
    //  An `ImageRGB32` stores each pixel as the bytes B, G, R, A, which OpenCV
    //  calls BGRA. JPEG has no alpha, so drop it first.
    cv::Mat bgr_image;
    cv::cvtColor(to_OpenCV_ref(image), bgr_image, cv::COLOR_BGRA2BGR);
    std::vector<uint8_t> jpeg_bytes;
    cv::imencode(".jpg", bgr_image, jpeg_bytes, {cv::IMWRITE_JPEG_QUALITY, SCREENSHOT_JPEG_QUALITY});
    std::string jpeg_base64;
    base64_encode(jpeg_base64, std::string(jpeg_bytes.begin(), jpeg_bytes.end()));
    return jpeg_base64;
}


//  Given a console ID and the widest image the agent wants, return the
//  console's current frame as a JPEG image block, shrunk to "max_width" if it
//  is wider.
//  Throw `std::runtime_error` if the console is gone or has no video.
McpContent take_screenshot(uint64_t console_id, size_t max_width){
    std::shared_ptr<const ImageRGB32> frame;
    std::string error = ProgramTracker::instance().grab_screenshot(console_id, frame);
    if (!error.empty()){
        throw std::runtime_error(error);
    }
    if (frame == nullptr || !*frame){
        throw std::runtime_error(std::format(
            "Console {} has no video. Ask the user to select the capture card in SerialPrograms.", console_id
        ));
    }
    if (frame->width() <= max_width){
        return McpContent::make_image(encode_jpeg_base64(*frame), "image/jpeg");
    }
    const size_t scaled_height = frame->height() * max_width / frame->width();
    ImageRGB32 scaled_frame = frame->scale_to(max_width, scaled_height);
    return McpContent::make_image(encode_jpeg_base64(scaled_frame), "image/jpeg");
}


//  Given a console ID and the program that owns it, if any, return a line
//  about the console for get_status, e.g.
//  "Console 3 (program 2): video 1920x1080, controller 0: NS1: Wired Pro Controller, ready".
std::string describe_console(uint64_t console_id, const std::optional<uint64_t>& program_id){
    std::string description = program_id.has_value()
        ? std::format("Console {} (program {})", console_id, program_id.value())
        : std::format("Console {} (no program)", console_id);
    std::string error = ProgramTracker::instance().run_on_console(
        console_id,
        [&](TrackableConsole& console){
            std::shared_ptr<const ImageRGB32> frame = console.video_feed().snapshot().frame;
            description += frame != nullptr && *frame
                ? std::format(": video {}x{}", frame->width(), frame->height())
                : std::string(": no video");
            if (console.controllers() == 0){
                description += ", no controller";
                return;
            }
            for (size_t index = 0; index < console.controllers(); index++){
                ControllerSession& controller = console.controller(index);
                description += std::format(
                    ", controller {}: {}, {}{}",
                    index,
                    CONTROLLER_TYPE_STRINGS.get_string(controller.controller_type()),
                    controller.ready() ? "ready" : "not ready",
                    controller.input_enabled() ? "" : ", input turned off"
                );
            }
        }
    );
    if (!error.empty()){
        description += ": closed";
    }
    return description;
}


//  Return the get_status text: SerialPrograms' version, the open programs and
//  their states, and each console's video and controller.
std::string describe_status(){
    ProgramTracker& tracker = ProgramTracker::instance();
    std::map<uint64_t, ProgramTrackingState> programs = tracker.all_programs();
    std::map<uint64_t, std::optional<uint64_t>> console_to_program = tracker.all_consoles();

    std::string status = "SerialPrograms " + PROGRAM_VERSION + "\n\nPrograms:\n";
    if (programs.empty()){
        status += "- None. The open panel is not a program, or no panel is open.\n";
    }
    for (const auto& [program_id, program] : programs){
        status += std::format(
            "- Program {}: {} ({})\n", program_id, program.program_name, program_state_name(program.state)
        );
        if (!program.stats.empty()){
            status += "  Stats: " + program.stats + "\n";
        }
    }

    status += "\nConsoles:\n";
    if (console_to_program.empty()){
        status += "- None. Ask the user to open a program or the Virtual Console in SerialPrograms.\n";
    }
    for (const auto& [console_id, program_id] : console_to_program){
        status += "- " + describe_console(console_id, program_id) + "\n";
    }
    status += "\nrun_controller_commands uses controller 0 unless you pass controller_index.";
    return status;
}


}



void McpToolCanceller::reset(){
    std::lock_guard<Mutex> lg(m_lock);
    m_cancelled = false;
}
void McpToolCanceller::cancel(){
    std::lock_guard<Mutex> lg(m_lock);
    m_cancelled = true;
    m_cv.notify_all();
}
void McpToolCanceller::wait_until(WallClock deadline){
    std::unique_lock<Mutex> lg(m_lock);
    const WallClock now = current_time();
    if (deadline > now){
        m_cv.wait_for(lg, deadline - now, [this]{ return m_cancelled; });
    }
    if (m_cancelled){
        throw std::runtime_error("The MCP server is stopping, so this call ended early.");
    }
}
void McpToolCanceller::wait_for(Milliseconds duration){
    wait_until(current_time() + duration);
}


void register_mcp_tools(
    Mcp::ToolRegistry& tools,
    McpToolCanceller& canceller,
    std::function<void()> close_app
){
    //  Properties shared by several tools. Each is one "name": {schema} entry.
    const std::string console_id_property = R"("console_id": {
        "type": "integer", "minimum": 1,
        "description": "The console to use, from get_status. Omit it when only one console is open."
    })";
    const std::string screenshot_property = R"("screenshot": {
        "type": "boolean", "default": true,
        "description": "Return a screenshot after the inputs."
    })";
    const std::string settle_ms_property = R"("settle_ms": {
        "type": "integer", "minimum": 0, "maximum": 10000, "default": 500,
        "description": "Wait this long after the inputs finish before taking the screenshot."
    })";
    const std::string program_id_property = R"("program_id": {
        "type": "integer", "minimum": 1,
        "description": "The program to use, from get_status. Omit it when only one program is open."
    })";
    const std::string no_arguments_schema = R"({"type": "object", "properties": {}, "additionalProperties": false})";

    tools.add_tool(
        "get_status",
        "List the open program and its consoles: the program's state and stats, "
        "and each console's video and controller.",
        parse_json(no_arguments_schema),
        [](const JsonValue&){
            return McpToolResult::text(describe_status());
        }
    );

    tools.add_tool(
        "screenshot",
        "Capture the Switch's screen as a JPEG image.",
        parse_json(R"({"type": "object", "properties": {)" + console_id_property + R"(,
            "max_width": {
                "type": "integer", "minimum": 64, "maximum": 3840, "default": 1280,
                "description": "Shrink the image to at most this many pixels wide."
            }
        }, "additionalProperties": false})"),
        [](const JsonValue& arguments_value){
            const JsonObject& arguments = arguments_value.to_object_throw();
            const uint64_t console_id = resolve_console_id(arguments);
            McpToolResult result;
            result.content.emplace_back(
                take_screenshot(console_id, (size_t)get_integer_argument(arguments, "max_width"))
            );
            return result;
        }
    );

    tools.add_tool(
        "run_controller_commands",
        "Send commands to a console's controller, one after another, then return a screenshot. "
        "Each command lasts its duration_ms, and the next one starts right after it.\n"
        "The controller reads each command in its own format. get_status shows each console's controllers.\n"
        "- Pro Controller and Wired Controller: buttons to hold together, joined by commas, e.g. \"A\" or \"L,R\". "
        "The buttons are A B X Y L R ZL ZR + - Home Capture, LJ and RJ (pressing a stick in), "
        "and Up Down Left Right for the D-pad (\"Up,Right\" is a diagonal). "
        "Add |JSL:x:y or |JSR:x:y to tilt the left or right stick, with x and y from -1 to 1 "
        "(+x is right, +y is up), e.g. \"JSL:0:1\" walks forward and \"B|JSL:1:0\" runs right while holding B.\n"
        "- Left or Right Joycon: the same, with JS:x:y for its one stick.\n"
        "- \"wait\" holds nothing for duration_ms. Two presses of the same button in a row run together "
        "into one long press, so put a wait between them: "
        "\"Down\" 80 ms, \"wait\" 300 ms, \"Down\" 80 ms moves down a menu twice.",
        parse_json(R"({"type": "object", "properties": {
            "commands": {
                "type": "array", "minItems": 1, "maxItems": 100,
                "description": "The commands, in the order to run them.",
                "items": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "What the controller does, e.g. \"A\", \"B|JSL:0:1\" or \"wait\"."
                        },
                        "duration_ms": {
                            "type": "integer", "minimum": 0, "maximum": 60000,
                            "description": "How long the command lasts. A button press usually needs 80 ms."
                        }
                    },
                    "required": ["command", "duration_ms"],
                    "additionalProperties": false
                }
            },
            "controller_index": {
                "type": "integer", "minimum": 0, "default": 0,
                "description": "Which of the console's controllers to use, from get_status. Most consoles have only controller 0."
            },
            )" + console_id_property + "," + screenshot_property + "," + settle_ms_property + R"(
        }, "required": ["commands"], "additionalProperties": false})"),
        [&canceller](const JsonValue& arguments_value){
            const JsonObject& arguments = arguments_value.to_object_throw();
            const std::vector<ControllerCommand> commands = read_controller_commands(arguments);
            const uint64_t console_id = resolve_console_id(arguments);
            const uint64_t controller_index = (uint64_t)get_integer_argument(arguments, "controller_index");
            play_controller_commands(console_id, controller_index, commands, canceller);

            McpToolResult result = McpToolResult::text(std::format(
                "Ran {} command{} on controller {} of console {}.",
                commands.size(), commands.size() == 1 ? "" : "s", controller_index, console_id
            ));
            if (!arguments.get_boolean_throw("screenshot")){
                return result;
            }
            canceller.wait_for(Milliseconds(get_integer_argument(arguments, "settle_ms")));
            result.content.emplace_back(take_screenshot(console_id, INPUT_TOOL_SCREENSHOT_WIDTH));
            return result;
        }
    );

    tools.add_tool(
        "start_program",
        "Start the open program, as if the user clicked its Start button. "
        "It then controls the Switch until it finishes or stop_program is called.",
        parse_json(R"({"type": "object", "properties": {)" + program_id_property + R"(}, "additionalProperties": false})"),
        [&canceller](const JsonValue& arguments_value){
            const uint64_t program_id = resolve_program_id(arguments_value.to_object_throw());
            std::string error = ProgramTracker::instance().start_program(program_id);
            if (!error.empty()){
                throw std::runtime_error(error);
            }
            const ProgramState state = wait_for_program_state(
                program_id, ProgramState::RUNNING, PROGRAM_START_TIMEOUT, canceller
            );
            if (state != ProgramState::RUNNING){
                return McpToolResult::error(std::format(
                    "Program {} is still {}. Call get_logs to see why it did not start.",
                    program_id, program_state_name(state)
                ));
            }
            return McpToolResult::text(std::format("Program {} is running.", program_id));
        }
    );

    tools.add_tool(
        "stop_program",
        "Stop the running program, as if the user clicked its Stop button.",
        parse_json(R"({"type": "object", "properties": {)" + program_id_property + R"(}, "additionalProperties": false})"),
        [&canceller](const JsonValue& arguments_value){
            const uint64_t program_id = resolve_program_id(arguments_value.to_object_throw());
            std::string error = ProgramTracker::instance().stop_program(program_id);
            if (!error.empty()){
                throw std::runtime_error(error);
            }
            const ProgramState state = wait_for_program_state(
                program_id, ProgramState::STOPPED, PROGRAM_STOP_TIMEOUT, canceller
            );
            return McpToolResult::text(std::format("Program {} is {}.", program_id, program_state_name(state)));
        }
    );

    tools.add_tool(
        "get_logs",
        "Return the latest lines of SerialPrograms' log, oldest first: "
        "what the program did, connection problems and errors.",
        parse_json(R"({"type": "object", "properties": {
            "count": {
                "type": "integer", "minimum": 1, "maximum": 500, "default": 50,
                "description": "How many lines to return."
            }
        }, "additionalProperties": false})"),
        [](const JsonValue& arguments_value){
            const int64_t count = get_integer_argument(arguments_value.to_object_throw(), "count");
            std::string log_text;
            for (const LogLine& line : global_last_log_history().get_recent((size_t)count)){
                log_text += line.text + "\n";
            }
            return McpToolResult::text(std::move(log_text));
        }
    );

    tools.add_tool(
        "shutdown_app",
        "Close SerialPrograms, as if the user closed its main window. "
        "This stops any running program and ends this MCP connection.",
        parse_json(no_arguments_schema),
        [close_serial_programs = std::move(close_app)](const JsonValue&){
            global_logger_tagged().log("[McpServer] An agent asked to close SerialPrograms.", COLOR_BLUE);
            close_serial_programs();
            return McpToolResult::text("SerialPrograms is closing.");
        }
    );
}



}
}
