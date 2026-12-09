"""Coverage lookup in a callback must preserve other threads' event loops."""

import asyncio
from threading import Event, Thread


def foreign_loop_comparisons(open_scope):
    target = asyncio.SelectorEventLoop()
    ready, release = Event(), Event()
    comparisons, failures = [], []
    observing = False

    class OtherLoop(asyncio.SelectorEventLoop):
        def __hash__(self):
            return object.__hash__(target)

        def __eq__(self, other):
            if observing and other is target:
                comparisons.append(True)
            return self is other

    async def hold_task():
        # Keep a genuine task registered during the other thread's callback.
        ready.set()
        if not release.wait(10):
            raise RuntimeError("The callback did not finish")

    def run_foreign_task():
        try:
            loop = OtherLoop()
            try:
                loop.run_until_complete(hold_task())
            finally:
                loop.close()
        except BaseException as error:
            failures.append(error)
            ready.set()

    def callback():
        nonlocal observing
        try:
            observing = True
            with open_scope():
                pass
        except BaseException as error:
            failures.append(error)
        finally:
            observing = False
            target.stop()

    thread = Thread(target=run_foreign_task)
    thread.start()
    try:
        if not ready.wait(10):
            raise RuntimeError("The foreign task did not start")
        if not failures:
            target.call_soon(callback)
            target.run_forever()
    finally:
        release.set()
        thread.join(10)
        target.close()
    if thread.is_alive():
        raise RuntimeError("The foreign task did not exit")
    if failures:
        raise failures[0]
    return len(comparisons)


def test_callback_coverage_does_not_compare_a_foreign_registered_loop():
    from supervised_nmf import projection_warning_coverage

    assert foreign_loop_comparisons(projection_warning_coverage) == 0
