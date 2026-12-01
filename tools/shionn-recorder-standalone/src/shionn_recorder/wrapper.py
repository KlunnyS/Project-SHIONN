"""Local Portal 2 netconsole transport extracted from SHIONN."""

import socket
import sys


class Portal2Controller:
    def __init__(self, port=8020, log_file="portal2_console.log"):
        self.port = port
        self.sock = None
        self.ui = None
        self.policy_keyboard = None
        self.policy_virtual_keys = {}
        self.recorder = None
        self.log_file = log_file
        self.event_buffer = []  # Stores recent console lines for I/O checking
        self.trace_mouse_moves = True
        # Clear the log file at startup
        if self.log_file:
            with open(self.log_file, 'w') as f:
                f.write("--- Portal 2 Console Log ---\n")

    def connect(self):
        """Attempts to connect to the Portal 2 netconport."""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(2.0)
        try:
            self.sock.connect(("127.0.0.1", self.port))
            print(f"Connected to Portal 2 console on port {self.port}.")
            # Make the socket non-blocking for reading
            self.sock.setblocking(False)
            return True
        except Exception as e:
            self.disconnect()
            print(f"Failed to connect to Portal 2: {e}")
            return False

    def send_command(self, cmd):
        """Sends a raw command to the developer console."""
        if self.sock:
            try:
                self.sock.sendall((cmd + "\n").encode('utf-8'))
                return True
            except Exception as e:
                print(f"Error sending command '{cmd}': {e}")
        return False

    def read_console(self, print_to_terminal=False):
        """Reads available output from the developer console and logs it."""
        if not self.sock:
            return ""

        output = ""
        try:
            while True:
                data = self.sock.recv(4096)
                if not data:
                    raise ConnectionError("Portal 2 closed its netconsole connection")
                decoded = data.decode('utf-8', errors='ignore')
                output += decoded
                # Optionally print to terminal
                if print_to_terminal:
                    sys.stdout.write(decoded)
                    sys.stdout.flush()
        except BlockingIOError:
            # No more data available to read right now
            pass
        except Exception as e:
            raise ConnectionError(f"Portal 2 netconsole read failed: {e}") from e

        observer = getattr(self, 'console_observer', None)
        if output and callable(observer):
            observer(output)

        if output:
            self.event_buffer.extend(output.splitlines())
            # Keep buffer from growing infinitely
            if len(self.event_buffer) > 1000:
                self.event_buffer = self.event_buffer[-1000:]

        if output and self.log_file:
            import datetime
            ts = datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S.%f] ")
            # Prefix every line with the timestamp
            formatted = ts + output.replace('\n', '\n' + ts)
            # Remove trailing empty prefix if output ended in newline
            if formatted.endswith(ts):
                formatted = formatted[:-len(ts)]

            with open(self.log_file, 'a') as f:
                f.write(formatted)

        return output

    def disconnect(self):
        if self.sock:
            self.sock.close()
            self.sock = None
        if self.ui:
            self.ui.close()
            self.ui = None
        if self.policy_keyboard is not None:
            self.policy_keyboard.close()
            self.policy_keyboard = None
        self.policy_virtual_keys.clear()
