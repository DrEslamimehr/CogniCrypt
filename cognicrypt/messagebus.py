"""
ZeroMQ Message Bus — Section 5.1.

Implements shared message bus (ZeroMQ 4.3.5) for communication between:
  1. Concolic Execution Engine
  2. LLM Path Prioritizer
  3. Vulnerability Classifier
  4. RL Feedback Module
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable, Optional

import zmq

from cognicrypt.config import MessageBusConfig

logger = logging.getLogger(__name__)


class MessageBus:
    """
    ZeroMQ-based message bus for CogniCrypt component communication.

    Supports pub/sub pattern for loose coupling between components.
    """

    def __init__(self, config: MessageBusConfig | None = None):
        self.config = config or MessageBusConfig()
        self.context = zmq.Context()
        self._publishers: dict[str, zmq.Socket] = {}
        self._subscribers: dict[str, zmq.Socket] = {}
        self._handlers: dict[str, list[Callable]] = {}
        self._running = False
        self._threads: list[threading.Thread] = []

        if not self.config.enabled:
            logger.info("Message bus disabled")
            return

        logger.info("Message bus initialized (ZeroMQ %s)", zmq.zmq_version())

    def publish(self, topic: str, endpoint: str, data: dict) -> None:
        """
        Publish a message to a topic.

        Args:
            topic: Message topic (e.g., "path_constraint", "classification").
            endpoint: ZeroMQ endpoint to publish on.
            data: Message payload (JSON-serializable dict).
        """
        if not self.config.enabled:
            return

        if endpoint not in self._publishers:
            sock = self.context.socket(zmq.PUB)
            sock.bind(endpoint)
            self._publishers[endpoint] = sock
            logger.debug("Publisher bound to %s", endpoint)

        message = json.dumps({"topic": topic, "data": data}).encode()
        self._publishers[endpoint].send_multipart(
            [topic.encode(), message]
        )

    def subscribe(
        self, topic: str, endpoint: str, handler: Callable[[dict], None]
    ) -> None:
        """
        Subscribe to a topic and register a handler.

        Args:
            topic: Message topic to subscribe to.
            endpoint: ZeroMQ endpoint to connect to.
            handler: Callback function receiving the message data dict.
        """
        if not self.config.enabled:
            return

        key = f"{endpoint}:{topic}"
        if key not in self._subscribers:
            sock = self.context.socket(zmq.SUB)
            sock.connect(endpoint)
            sock.setsockopt_string(zmq.SUBSCRIBE, topic)
            self._subscribers[key] = sock
            self._handlers.setdefault(key, [])
            logger.debug("Subscriber connected to %s for topic '%s'", endpoint, topic)

        self._handlers[key].append(handler)

    def start(self) -> None:
        """Start background listener threads for all subscriptions."""
        if not self.config.enabled:
            return

        self._running = True
        for key, sock in self._subscribers.items():
            t = threading.Thread(
                target=self._listener_loop,
                args=(key, sock),
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        logger.info("Message bus started with %d subscriptions", len(self._subscribers))

    def stop(self) -> None:
        """Stop all listener threads and close sockets."""
        self._running = False
        for t in self._threads:
            t.join(timeout=2.0)
        for sock in self._publishers.values():
            sock.close()
        for sock in self._subscribers.values():
            sock.close()
        self.context.term()
        logger.info("Message bus stopped")

    def _listener_loop(self, key: str, sock: zmq.Socket) -> None:
        """Background listener for a subscription."""
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)

        while self._running:
            events = dict(poller.poll(timeout=500))
            if sock in events:
                try:
                    _topic, message = sock.recv_multipart()
                    payload = json.loads(message.decode())
                    data = payload.get("data", {})
                    for handler in self._handlers.get(key, []):
                        try:
                            handler(data)
                        except Exception as e:
                            logger.error("Handler error for %s: %s", key, e)
                except Exception as e:
                    logger.error("Message receive error on %s: %s", key, e)


class InProcessBus:
    """
    In-process message bus (no ZeroMQ) for single-process deployments.
    Useful for testing and lightweight setups.
    """

    def __init__(self):
        self._handlers: dict[str, list[Callable]] = {}

    def publish(self, topic: str, endpoint: str, data: dict) -> None:
        for handler in self._handlers.get(topic, []):
            handler(data)

    def subscribe(
        self, topic: str, endpoint: str, handler: Callable[[dict], None]
    ) -> None:
        self._handlers.setdefault(topic, []).append(handler)

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass
