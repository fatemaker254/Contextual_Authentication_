import csv
import time
from pynput import keyboard
import os

OUTPUT_FILE = "raw_keystrokes.csv"

class Recorder:

    def __init__(self, user):
        self.user = user
        self.session = 0
        self.data = []

        # Create file only if it doesn't exist (NO header to match old format)
        if not os.path.exists(OUTPUT_FILE):
            open(OUTPUT_FILE, "w").close()

    def get_key_code(self, key):
        try:
            return ord(key.char)
        except:
            if key == keyboard.Key.space:
                return 32
            elif key == keyboard.Key.enter:
                return 13
            elif key == keyboard.Key.backspace:
                return 8
            else:
                return None  # ignore other special keys

    def on_press(self, key):
        k = self.get_key_code(key)

        if key == keyboard.Key.enter:
            print()
            self.save()
            print(f"\nSession {self.session}: ", end="", flush=True)
            return

        elif key == keyboard.Key.esc:
            print("\nStopping...")
            return False

        elif key == keyboard.Key.backspace:
            print("\b \b", end="", flush=True)

        elif key == keyboard.Key.space:
            print(" ", end="", flush=True)

        elif hasattr(key, 'char') and key.char:
            print(key.char, end="", flush=True)

        if k is not None:
            self.data.append([
                self.user,
                self.session,
                k,
                "Down",
                int(time.time() * 1000)
            ])

    def on_release(self, key):
        k = self.get_key_code(key)

        if k is not None:
            self.data.append([
                self.user,
                self.session,
                k,
                "Up",
                int(time.time() * 1000)
            ])

    def save(self):
        if len(self.data) > 5:
            with open(OUTPUT_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(self.data)

            print(f"Session {self.session} saved")
            self.session += 1

        self.data = []

    def start(self):
        print("\nType ANY sentence (ENTER to save, ESC to stop)\n")
        print(f"Session {self.session}: ", end="", flush=True)

        with keyboard.Listener(
            on_press=self.on_press,
            on_release=self.on_release
        ) as listener:
            listener.join()


if __name__ == "__main__":
    user = input("Enter username: ")
    Recorder(user).start()