"""
Event bus — in-process publish/subscribe for game events.

Decouples event *producers* (the cognitive loop, which detects events) from
*observers* (visualization, persistence, metrics, spatial-cache
invalidation, future learning hooks).  The core publishes to the bus; the
composition root (main.py) wires subscribers in.  This keeps the agent /
internal-representation code free of any dependency on viz or other
side-channel concerns — the dependency arrow points outward.

Two consumption modes, kept deliberately distinct:
  - Pull (in-loop): the decider reads WorkingMemory.events synchronously
    because it needs them to choose this step's action.
  - Push (side-channel): observers subscribe to the bus and merely react.
    They never feed back into the decision pipeline.

The bus is synchronous and in-process: publish() runs each matching handler
inline.  A handler that raises is logged and skipped, so a buggy or
optional subscriber (e.g. a visualizer) can never crash the game loop.  A
handler that needs to do slow work should hand off to its own thread/queue.
"""
from __future__ import annotations

import logging
from typing import Callable

from agent.events import Event

log = logging.getLogger(__name__)

Handler = Callable[[Event], None]


class EventBus:
    """Minimal typed publish/subscribe bus.

    Subscribe with an optional set of event types; isinstance filtering
    means subscribing to a base class (e.g. MapEvent) delivers every
    subclass (TilesDiscovered, ...).  Subscribing with no types receives
    everything.

    Usage::

        bus = EventBus()
        bus.subscribe(viewer.on_event, TilesDiscovered, CityEvent)
        bus.subscribe(logger.log_any)            # all events
        ...
        bus.publish_all(detector.detect(prev, curr))
    """

    def __init__(self) -> None:
        # Each entry: (handler, types tuple or None-for-all).
        self._subscribers: list[tuple[Handler, tuple[type, ...] | None]] = []

    def subscribe(self, handler: Handler, *event_types: type) -> Handler:
        """Register *handler* for the given event types (all if none given).

        Returns the handler so it can be stored for later unsubscribe().
        """
        self._subscribers.append((handler, event_types or None))
        return handler

    def unsubscribe(self, handler: Handler) -> None:
        """Remove all registrations of *handler*."""
        self._subscribers = [s for s in self._subscribers if s[0] is not handler]

    def publish(self, event: Event) -> None:
        """Deliver one event to every matching subscriber (errors isolated)."""
        for handler, types in self._subscribers:
            if types is None or isinstance(event, types):
                try:
                    handler(event)
                except Exception:
                    log.exception("event subscriber %r failed on %r",
                                  handler, event)

    def publish_all(self, events: list[Event]) -> None:
        """Publish a batch of events in order."""
        for event in events:
            self.publish(event)

    def __repr__(self) -> str:
        return f"EventBus({len(self._subscribers)} subscribers)"
