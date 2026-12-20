"""mac only: the right option key is the button too. hold it anywhere, say a name, let go.
macos asks once: System Settings -> Privacy & Security -> Input Monitoring -> your terminal. does nothing on the pi."""
import sys

if sys.platform == "darwin":
    from pynput import keyboard
    from hardware import button

    KEY = keyboard.Key.alt_r

    def hold(down):
        return lambda key: key == KEY and (button.pin.drive_low() if down else button.pin.drive_high())  # the simulator's fake pin

    keyboard.Listener(on_press=hold(True), on_release=hold(False), daemon=True).start()
