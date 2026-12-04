#!/usr/bin/env python2
"""NAOqi Bridge — TCP server that controls Pepper robot.

Runs on the host machine (Python 2 with NAOqi SDK).
Listens on a TCP port for commands from the Docker container
(pepper_tts_python extension) and controls Pepper accordingly.

Usage:
    python2 main.py --ip PEPPER_IP [--port 9559] [--bridge-port 5001]
"""

import argparse
import logging
import socket
import sys

import qi  # type: ignore

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)
logging.getLogger().setLevel(logging.INFO)
logging.getLogger().addHandler(console_handler)

# Default Pepper connection
DEFAULT_PEPPER_IP = "192.168.0.163"
DEFAULT_NAOQI_PORT = 9559
DEFAULT_BRIDGE_PORT = 5001
BUFFER_SIZE = 1024 * 4  # 4096 bytes


class PepperBridge:
    """TCP server that receives commands and controls Pepper via NAOqi."""

    def __init__(self, session, face_size=0.1):
        super().__init__()

        # NAOqi services
        self.animation_player_service = session.service("ALAnimationPlayer")
        self.animation_speech_player = session.service("ALAnimatedSpeech")
        self.motion_service = session.service("ALMotion")
        self.tracker_service = session.service("ALTracker")
        self.posture_service = session.service("ALRobotPosture")
        self.audio_player_service = session.service("ALAudioDevice")

        self.audio_player_service.setOutputVolume(0)

        # Initialize robot
        self.motion_service.wakeUp()
        self.posture_service.goToPosture("StandInit", 0.5)
        self.motion_service.setAngles("Head", [0.0, 0.0], 0.6)

        # Face tracking
        self.tracker_service.registerTarget("Face", face_size)
        self.tracker_service.setMode("Head")
        self.tracker_service.track("Face")

        # Set autonomous life to interactive
        self.autonomous_life = session.service("ALAutonomousLife")
        state = self.autonomous_life.getState()
        logging.getLogger().info("[BRIDGE] ALAutonomousLife state: %s", state)
        self.autonomous_life.setState("interactive")
        logging.getLogger().info("[BRIDGE] ALAutonomousLife set to interactive")
        logging.getLogger().info("[BRIDGE] Pepper initialized and ready")

    def wake_up(self):
        """Ensure Pepper is ready: volume up, face tracking active."""
        logging.getLogger().info("[BRIDGE] Ensuring Pepper is ready...")
        self.tracker_service.track("Face")
        logging.getLogger().info("[BRIDGE] Pepper ready")

    def serve(self, port):
        """Start TCP server and handle connections (with reconnection loop)."""
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind(("0.0.0.0", port))
        server_socket.listen(1)
        logging.getLogger().info("[BRIDGE] Listening on 0.0.0.0:%d", port)

        while True:
            logging.getLogger().info("[BRIDGE] Waiting for Docker extension to connect...")
            client_socket, address = server_socket.accept()
            logging.getLogger().info("[BRIDGE] Connected from: %s", str(address))

            # Wake Pepper on each new connection (in case _final put it to rest)
            self.wake_up()
            self._is_listening = True

            try:
                self._handle_connection(client_socket)
            except Exception as e:  # noqa: BLE001
                logging.getLogger().error("[BRIDGE] Connection error: %s", e)
            finally:
                try:
                    client_socket.close()
                except Exception:  # noqa: BLE001, S110
                    pass

            logging.getLogger().info(
                "[BRIDGE] Connection closed. "
                "Waiting for new connection (Docker restart)..."
            )

    def _handle_connection(self, client_socket):
        """Process messages from a single connection (newline-delimited)."""
        buffer = ""
        while True:
            try:
                data = client_socket.recv(BUFFER_SIZE)
                if not data:
                    logging.getLogger().info("[BRIDGE] Client disconnected (empty read)")
                    break

                buffer += data.decode("utf-8")

                # Process all complete newline-delimited messages
                while "\n" in buffer:
                    message, buffer = buffer.split("\n", 1)
                    message = message.strip()
                    if not message:
                        continue

                    logging.getLogger().info("[BRIDGE] Received: %s", message)
                    should_break = self._process_message(client_socket, message)
                    if should_break:
                        return

            except OSError as e:
                logging.getLogger().error("[BRIDGE] Socket error: %s", e)
                break
            except Exception as e:  # noqa: BLE001
                logging.getLogger().error("[BRIDGE] Error: %s", e)
                break

    def _process_message(self, client_socket, message):
        """Process a single protocol message. Returns True to close connection."""

        if message == "_final":
            logging.getLogger().info("[BRIDGE] Final — closing connection (Pepper stays active)")
            return True

        elif message == "_BACKCHANNEL_MOVEMENT":
            animation_name = "animations/Stand/Gestures/Yes_1"
            logging.getLogger().info(
                f"[BRIDGE] Playing backchannel movement animation: {animation_name}"
            )
            self.animation_player_service.run(animation_name)

        elif message.startswith("_TEXT_MOVEMENT_"):
            text = message[len("_TEXT_MOVEMENT_") :]
            logging.getLogger().info(f"[BRIDGE] Playing animation for text: {text}")
            # Map text to animation name (this is just an example, customize as needed)
            self.animation_speech_player.say(text)

        else:
            logging.getLogger().warning("[BRIDGE] Unknown message: %s", message)

        return False


def main():
    parser = argparse.ArgumentParser(
        description="NAOqi Bridge — TCP server for Pepper robot control"
    )
    parser.add_argument(
        "--ip",
        type=str,
        default=DEFAULT_PEPPER_IP,
        help=f"Pepper robot IP address (default: {DEFAULT_PEPPER_IP})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_NAOQI_PORT,
        help=f"NAOqi port (default: {DEFAULT_NAOQI_PORT})",
    )
    parser.add_argument(
        "--bridge-port",
        type=int,
        default=DEFAULT_BRIDGE_PORT,
        help=f"TCP bridge port to listen on (default: {DEFAULT_BRIDGE_PORT})",
    )
    parser.add_argument(
        "--facesize",
        type=float,
        default=0.1,
        help="Face width for tracking (default: 0.1)",
    )
    args = parser.parse_args()

    # Connect to Pepper via NAOqi using qi.Session (more reliable than qi.Application)
    connection_url = "tcp://" + args.ip + ":" + str(args.port)
    logging.getLogger().info("[BRIDGE] Connecting to Pepper at %s", connection_url)

    try:
        session = qi.Session()
        session.connect(connection_url)
        logging.getLogger().info("[BRIDGE] Connected to Pepper")
    except RuntimeError as e:
        logging.getLogger().error(
            "[BRIDGE] Cannot connect to NAOqi at %s:%d — %s",
            args.ip,
            args.port,
            e,
        )
        sys.exit(1)

    # Initialize Pepper and start TCP server
    bridge = PepperBridge(session, face_size=args.facesize)

    logging.getLogger().info("[BRIDGE] Starting TCP server on port %d", args.bridge_port)
    bridge.serve(args.bridge_port)


if __name__ == "__main__":
    main()
