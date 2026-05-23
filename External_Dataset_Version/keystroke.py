import csv
import time
from pynput import keyboard

OUTPUT_FILE = "raw_keystrokes.csv"

class Recorder:

    def __init__(self, user):
        self.user = user
        self.session = 0
        self.data = []

    def on_press(self, key):
        try:
            char = key.char
            print(char, end="", flush=True)
            k = ord(char)
        except:
            if key == keyboard.Key.space:
                print(" ", end="", flush=True)
                k = 32
            elif key == keyboard.Key.enter:
                print()
                self.save()
                print(f"\nSession {self.session}: ", end="", flush=True)
                return
            elif key == keyboard.Key.backspace:
                print("\b \b", end="", flush=True)
                return
            elif key == keyboard.Key.esc:
                print("\nStopping...")
                return False
            else:
                return

        self.data.append([
            self.user,
            self.session,
            k,
            "Down",
            int(time.time()*1000)
        ])

    def on_release(self, key):
        try:
            k = ord(key.char)
        except:
            if key == keyboard.Key.space:
                k = 32
            else:
                return

        self.data.append([
            self.user,
            self.session,
            k,
            "Up",
            int(time.time()*1000)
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