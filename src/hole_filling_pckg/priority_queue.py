"""
Filename: priority_queue.py
Author: Matúš Moravčík xmorav48
Brief: Implements a priority queue with custom entry structure using Numba for efficient processing.
"""

import heapq
import numba as nb
from typing import Tuple

from numba.experimental import jitclass


entry_type = (0, 0)

entry_spec = [
    ("priority", nb.types.f8),
    ("item", nb.typeof(entry_type)),
]


@jitclass(entry_spec)
class Entry:
    def __init__(self, priority: float, item: Tuple[int, int]):
        self.priority = priority
        self.item = item

    def __lt__(self, other):
        return self.priority < other.priority


typeQueueEntry = Entry.class_type.instance_type
typeQueue = nb.types.ListType(typeQueueEntry)
pq_spec = [("queue", typeQueue)]

@jitclass(pq_spec)
class PriorityQueue:

    def __init__(self):
        self.queue = nb.typed.List.empty_list(Entry(0.0, (0, 0)))

    def push(self, item: Entry) -> None:
        heapq.heappush(self.queue, item)

    def pop(self) -> Entry:
        if self.queue:
            return heapq.heappop(self.queue)
        else:
            raise KeyError("Queue is empty")

    def is_empty(self):
        return len(self.queue) == 0


if __name__ == "__main__":
    pq = PriorityQueue()
    pq.push(Entry(0.1, (0, 3)))
    pq.push(Entry(0.2, (0, 1)))
    pq.push(Entry(0.3, (0, 32)))
    pq.push(Entry(0.15, (0, 6)))

    while not pq.is_empty():
        print(pq.pop().item)
