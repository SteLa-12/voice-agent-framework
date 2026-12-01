"""Async TCP socket client for communicating with the NAOqi bridge.

The NAOqi bridge runs as a server on the host machine (Python 2).
This client (inside Docker) connects to it via host.docker.internal.

Protocol messages:
  -> "_stop_listening"    : Tell Pepper to set eyes to white (processing)
  -> "_sending{N}"        : File N is ready on Pepper, play it
  <- "reproducing"        : Pepper acknowledged and is playing audio
  -> "_end_sequence"      : All sentences for this turn are done
  <- "done"               : Pepper finished, eyes back to green (listening)
  -> "_final"             : Session ending, Pepper goes to rest
"""

import asyncio
import logging

logger = logging.getLogger("pepper_client")

BUFFER_SIZE = 1024 * 4  # 4096 bytes, matches old protocol


class PepperClient:
    def __init__(self, host: str, port: int):
        self._host = host
        self._port = port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    async def connect(self, retries: int = 60, delay: float = 2.0) -> None:
        """Connect to the NAOqi bridge with retry loop."""
        for attempt in range(1, retries + 1):
            try:
                self._reader, self._writer = await asyncio.open_connection(
                    self._host, self._port
                )
                self._connected = True
                logger.info(
                    f"Connected to NAOqi bridge at {self._host}:{self._port}"
                )
                return
            except (ConnectionRefusedError, OSError) as e:
                logger.warning(
                    f"Connection attempt {attempt}/{retries} failed: {e}"
                )
                if attempt < retries:
                    await asyncio.sleep(delay)

        raise ConnectionError(
            f"Could not connect to NAOqi bridge at {self._host}:{self._port} "
            f"after {retries} attempts"
        )

    async def send_message(self, message: str) -> None:
        """Send a text message to the bridge (newline-delimited)."""
        if not self._writer:
            raise ConnectionError("Not connected to NAOqi bridge")
        self._writer.write((message + "\n").encode("utf-8"))
        await self._writer.drain()
        logger.debug(f"Sent: {message}")

    async def recv_message(self, timeout: float = 30.0) -> str:
        """Receive a newline-delimited message from the bridge with timeout."""
        if not self._reader:
            raise ConnectionError("Not connected to NAOqi bridge")
        try:
            data = await asyncio.wait_for(
                self._reader.readline(), timeout=timeout
            )
            message = data.decode("utf-8").strip()
            logger.debug(f"Received: {message}")
            return message
        except asyncio.TimeoutError:
            raise TimeoutError(
                f"No response from NAOqi bridge within {timeout}s"
            )

    async def send_and_wait(
        self, message: str, expected: list[str] | None = None, timeout: float = 30.0
    ) -> str:
        """Send a message and wait for a response, optionally validating it."""
        await self.send_message(message)
        response = await self.recv_message(timeout=timeout)

        if expected and response not in expected:
            logger.warning(
                f"Unexpected response: '{response}', expected one of {expected}"
            )

        return response

    async def close(self) -> None:
        """Close the connection."""
        if self._writer:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass
        self._connected = False
        logger.info("Disconnected from NAOqi bridge")
