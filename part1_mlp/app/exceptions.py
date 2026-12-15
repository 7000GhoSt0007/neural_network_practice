"""Ошибки консольного приложения."""


class PracticeError(Exception):
    """Базовая ошибка практической работы."""


class InvalidInputError(PracticeError):
    """Некорректный ввод пользователя."""


class InvalidLayerSizeError(PracticeError):
    """Некорректный размер слоя."""


class MismatchedDataError(PracticeError):
    """Данные не соответствуют ожидаемой форме или формату."""


class FileOperationError(PracticeError):
    """Файл отсутствует либо операция чтения или записи недоступна."""
