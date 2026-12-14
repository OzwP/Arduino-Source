/*  Nintendo Switch Controller
 *
 *  From: https://github.com/PokemonAutomation/
 *
 */

#include "Common/Cpp/Strings/StringTools.h"
#include "Common/Cpp/Containers/Pimpl.tpp"
#include "ControllerInput/ControllerInput.h"
#include "ControllerInput/Gamepad/GamepadInput_State.h"
#include "ControllerInput/Keyboard/KeyboardInput_State.h"
#include "Controllers/RumbleListener.h"
#include "NintendoSwitch/NintendoSwitch_Settings.h"
#include "NintendoSwitch/Controllers/NintendoSwitch_ControllerButtons.h"
#include "NintendoSwitch/Controllers/NintendoSwitch_VirtualControllerState.h"
#include "NintendoSwitch_ProControllerState.h"
#include "NintendoSwitch_ProController.h"

//#include <iostream>
//using std::cout;
//using std::endl;

namespace PokemonAutomation{
namespace NintendoSwitch{

using namespace std::chrono_literals;


const char ProController::NAME[] = "Nintendo Switch: Pro Controller";





struct ProController::Data{
    ListenerSet<RumbleListener> m_rumble_listeners;
    std::map<KeyboardKey, ProControllerDeltas> m_keyboard_mapping;
};



void ProController::add_listener(RumbleListener& listener){
    m_data->m_rumble_listeners.add(listener);
}
void ProController::remove_listener(RumbleListener& listener){
    m_data->m_rumble_listeners.remove(listener);
}




ProController::ProController(Logger& logger)
    : m_data(CONSTRUCT_TOKEN)
{
    std::vector<std::shared_ptr<EditableTableRow>> mapping =
        ConsoleSettings::instance().KEYBOARD_MAPPINGS.PRO_CONTROLLER2.current_refs();

    for (const auto& deltas : mapping){
        const ProControllerFromKeyboardTableRow& row = static_cast<const ProControllerFromKeyboardTableRow&>(*deltas);
        m_data->m_keyboard_mapping[row.key] += row.snapshot();
    }
}
ProController::~ProController(){
}

ControllerClass ProController::controller_class() const noexcept{
    return ControllerClass::NintendoSwitch_ProController;
}





namespace{

//  Given a Pro Controller state whose buttons may include "BUTTON_UP",
//  "BUTTON_DOWN", "BUTTON_LEFT" and "BUTTON_RIGHT", move them to the D-pad, e.g.
//  BUTTON_UP | BUTTON_RIGHT becomes DPAD_UP_RIGHT. Those buttons are the left
//  Joy-Con's arrow buttons, named "Up", "Down", "Left" and "Right" in command
//  strings. The Pro Controller has a D-pad in their place and would drop them.
//  Return false for opposite directions, like up with down.
bool move_arrow_buttons_to_dpad(ProControllerState& state){
    const Button arrow_buttons = BUTTON_UP | BUTTON_DOWN | BUTTON_LEFT | BUTTON_RIGHT;
    const Button pressed_arrows = state.buttons & arrow_buttons;
    state.buttons ^= pressed_arrows;

    const bool up       = (pressed_arrows & BUTTON_UP) != BUTTON_NONE;
    const bool down     = (pressed_arrows & BUTTON_DOWN) != BUTTON_NONE;
    const bool left     = (pressed_arrows & BUTTON_LEFT) != BUTTON_NONE;
    const bool right    = (pressed_arrows & BUTTON_RIGHT) != BUTTON_NONE;
    if ((up && down) || (left && right)){
        return false;
    }
    if (up){
        state.dpad = right ? DPAD_UP_RIGHT : left ? DPAD_UP_LEFT : DPAD_UP;
    }else if (down){
        state.dpad = right ? DPAD_DOWN_RIGHT : left ? DPAD_DOWN_LEFT : DPAD_DOWN;
    }else if (right){
        state.dpad = DPAD_RIGHT;
    }else if (left){
        state.dpad = DPAD_LEFT;
    }
    return true;
}

}

bool ProController::run_string_command(Milliseconds duration, const std::string& command){
    //  stop
    //  replace
    //  wait
    //  A,B
    //  A,B|JSL:+0.5:-0.5
    //  Up,Right            (the D-pad, here up-right)

    std::vector<std::string> tokens = StringTools::split(command, "|");
    if (tokens.empty()){
        return false;
    }

    if (tokens[0] == "stop"){
        cancel_all_commands();
        return true;
    }
    if (tokens[0] == "replace"){
        replace_on_next_command();
        return true;
    }
    if (tokens[0] == "wait"){
        issue_nop(nullptr, duration);
        return true;
    }

    ProControllerState state;

    for (const std::string& token : tokens){
        if (token.starts_with("JSL")){
            std::vector<std::string> args = StringTools::split(token, ":");
            if (args.size() != 3){
                return false;
            }
            state.left_joystick.x = std::atof(args[1].data());
            state.left_joystick.y = std::atof(args[2].data());
            continue;
        }
        if (token.starts_with("JSR")){
            std::vector<std::string> args = StringTools::split(token, ":");
            if (args.size() != 3){
                return false;
            }
            state.right_joystick.x = std::atof(args[1].data());
            state.right_joystick.y = std::atof(args[2].data());
            continue;
        }
        state.buttons |= string_to_button(token, ",");
    }
    if (!move_arrow_buttons_to_dpad(state)){
        return false;
    }

    state.execute(nullptr, true, *this, duration);

    return true;
}



void ProController::run_controller_input(const ControllerInputState& state){
//    cout << "run_controller_input()" << endl;

    const auto execute_state = [this](const ProControllerState& controller_state){
        WallClock timestamp;
        if (controller_state.is_neutral()){
            timestamp = current_time();
            cancel_all_commands();
        }else{
            replace_on_next_command();

            timestamp = current_time();
            controller_state.execute(nullptr, false, *this, 2000ms);
        }

        on_command_input(timestamp, controller_state);
    };

    switch (state.type()){
    case ControllerInputType::HID_Keyboard:{
        ProControllerState controller_state;
        ProControllerDeltas deltas;
        const KeyboardInputState& lstate = static_cast<const KeyboardInputState&>(state);
        const std::map<KeyboardKey, ProControllerDeltas>& map = m_data->m_keyboard_mapping;

    //    cout << "keys() = " << lstate.keys().size() << endl;

        for (KeyboardKey key : lstate.keys()){
            auto iter = map.find(key);
            if (iter != map.end()){
                deltas += iter->second;
            }
        }

        deltas.to_state(controller_state);
        execute_state(controller_state);
        break;
    }
    case ControllerInputType::StandardGamepad:{
        const ProControllerState& controller_state = static_cast<const GamepadInputState&>(state).controller_state;
        execute_state(controller_state);
        break;
    }
    default:
        return;
    }
}


void ProController::on_rumble(double magnitude){
    m_data->m_rumble_listeners.run_method(&RumbleListener::on_rumble, magnitude);
}





}
}
