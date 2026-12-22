"""Очереди потоков чтения и ограниченная подача задач в пул процессов."""

import logging
import multiprocessing
from collections import deque
from contextlib import contextmanager
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from part2_prepare.app.scanner import read_array, scan

from .augment import augment

LOGGER = logging.getLogger(__name__)


def _put(queue, item, stop):
    while not stop.is_set():
        try:
            queue.put(item, timeout=0.1)
            return
        except Full:
            continue


def _get(queue, stop):
    while not stop.is_set():
        try:
            return queue.get(timeout=0.1)
        except Empty:
            continue
    return None


@contextmanager
def _read_pipeline(directory, extensions, readers):
    paths = Queue(maxsize=readers * 2)
    arrays = Queue(maxsize=readers * 2)
    stop = Event()
    lock = Lock()
    processed = 0

    def produce():
        """Передать пути в очередь и отправить маркеры завершения."""
        try:
            files = scan(directory, extensions)
            LOGGER.info("Найдено файлов: %d", len(files))
            for index, path in enumerate(files):
                _put(paths, (index, path), stop)
        except Exception as error:
            _put(arrays, error, stop)
        finally:
            for _ in range(readers):
                _put(paths, None, stop)

    def consume():
        """Прочитать пути, обновить счётчик и передать массивы."""
        nonlocal processed
        try:
            while (item := _get(paths, stop)) is not None:
                index, path = item
                image = read_array(path)
                with lock:
                    processed += 1
                    LOGGER.debug("Прочитан %s, счётчик=%d", path.name,
                                 processed)
                _put(arrays, (index, image), stop)
        except Exception as error:
            _put(arrays, error, stop)
        finally:
            _put(arrays, None, stop)

    def items():
        """Выдать пары (номер, массив) или передать ошибку чтения."""
        finished = 0
        while finished < readers:
            item = arrays.get()
            if isinstance(item, Exception):
                raise item
            if item is None:
                finished += 1
            else:
                yield item

    workers = [Thread(target=produce, name="producer")]
    workers.extend(
        Thread(target=consume, name=f"reader-{index + 1}")
        for index in range(readers)
    )
    started = []
    try:
        for thread in workers:
            thread.start()
            started.append(thread)
        yield items()
    finally:
        stop.set()
        for thread in started:
            thread.join()
        LOGGER.info("Потоки завершены, прочитано: %d", processed)


def parallel(directory, extensions, readers, processes, copies, seed):
    """Вернуть блоки изображений из directory в порядке путей.

    extensions — допустимые расширения; readers — число потоков,
    processes — число процессов; copies — копии на файл, seed — ГСЧ.
    """
    pending = deque()
    completed = {}

    def collect(result):
        """Сохранить полученный блок под номером исходного файла."""
        index, block = result
        completed[index] = block

    context = multiprocessing.get_context("spawn")
    pool = context.Pool(processes)
    try:
        with _read_pipeline(directory, extensions, readers) as items:
            for index, image in items:
                pending.append(pool.apply_async(
                    augment, ((index, image, copies, seed),), callback=collect
                ))
                if len(pending) >= processes * 2:
                    pending.popleft().get()
            while pending:
                pending.popleft().get()
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()
    return [completed[index] for index in sorted(completed)]
