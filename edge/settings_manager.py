import json
import os
import threading

SETTINGS_FILE = "/home/bimbo/railneuron/data/settings.json"

DEFAULT = {
    "email_enabled":   True,
    "email_recipient": "recipient@gmail.com",
    "sms_enabled":     True,
    "sms_phone":       "your_phone_number",
    "voice_enabled":   True,
    "reports_enabled": True
}

class SettingsManager:
    def __init__(self):
        self.lock     = threading.Lock()
        self.settings = DEFAULT.copy()
        self._load()
        print("[Settings] Manager initialised ✓")

    def _load(self):
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, 'r') as f:
                    loaded = json.load(f)
                    self.settings.update(loaded)
                print(f"[Settings] Loaded from disk")
            except Exception as e:
                print(f"[Settings] Load error: {e}")

    def _save(self):
        try:
            os.makedirs(
                os.path.dirname(SETTINGS_FILE), exist_ok=True
            )
            with open(SETTINGS_FILE, 'w') as f:
                json.dump(self.settings, f, indent=2)
        except Exception as e:
            print(f"[Settings] Save error: {e}")

    def get(self, key=None):
        with self.lock:
            if key:
                return self.settings.get(key)
            return self.settings.copy()

    def set(self, key, value):
        with self.lock:
            self.settings[key] = value
            self._save()
            print(f"[Settings] {key} = {value}")

    def update(self, new_settings):
        with self.lock:
            self.settings.update(new_settings)
            self._save()
            print(f"[Settings] Updated: {new_settings}")


_instance = None
def get_settings():
    global _instance
    if _instance is None:
        _instance = SettingsManager()
    return _instance


if __name__ == "__main__":
    s = get_settings()
    print("Current:", s.get())
    s.set("email_enabled", False)
    print("Updated:", s.get())
