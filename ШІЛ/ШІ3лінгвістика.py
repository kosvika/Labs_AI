import os
import re
import sys
import time

from google import genai


def safe_print(text: str) -> None:
    """Друк тексту, навіть якщо консоль має ascii-encoding."""
    try:
        print(text)
    except UnicodeEncodeError:
        fallback = text.encode("ascii", errors="replace").decode("ascii")
        print(fallback)


def is_retryable_error(error: Exception) -> bool:
    """Повертає True для тимчасових помилок (503/429)."""
    message = str(error).lower()
    return (
        "503" in message
        or "unavailable" in message
        or "429" in message
        or "resource_exhausted" in message
        or "rate limit" in message
    )


def get_retry_delay_seconds(error: Exception, fallback_seconds: int) -> int:
    """Пробує прочитати retryDelay із тексту помилки (наприклад, '58s')."""
    message = str(error)
    match = re.search(r"retryDelay'\s*:\s*'(\d+)s'", message)
    if match:
        return int(match.group(1))
    return fallback_seconds


def format_error_for_user(error: Exception) -> str:
    """Повертає коротке і зрозуміле повідомлення про помилку."""
    message = str(error).lower()
    if "resource_exhausted" in message or "quota" in message or "429" in message:
        return (
            "Вичерпано ліміт запитів API (429). "
            "Спробуйте пізніше або перевірте квоти/білінг Gemini."
        )
    if "503" in message or "unavailable" in message:
        return "Сервіс тимчасово недоступний (503). Спробуйте ще раз через хвилину."
    return f"Помилка запиту: {error}"


def send_with_retry(chat, user_input: str, max_attempts: int = 3):
    """Надсилає запит у чат з повторними спробами для тимчасових збоїв."""
    for attempt in range(1, max_attempts + 1):
        try:
            return chat.send_message(user_input)
        except Exception as error:
            if not is_retryable_error(error) or attempt == max_attempts:
                raise
            wait_seconds = get_retry_delay_seconds(error, fallback_seconds=attempt * 2)
            safe_print(
                f"Тимчасова помилка сервера ({error}). "
                f"Повтор через {wait_seconds} с..."
            )
            time.sleep(wait_seconds)


def main() -> None:
    # Для старих/нестандартних консолей Windows пробуємо ввімкнути UTF-8.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    # 1. Налаштування клієнта через змінну середовища
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Не знайдено GEMINI_API_KEY. "
            "Задайте ключ у змінній середовища перед запуском."
        )

    client = genai.Client(api_key=api_key)

    # 2. Створення сесії чату з актуальною моделлю
    chat = client.chats.create(
        model="gemini-2.5-flash",
        config={},
    )

    safe_print("=" * 50)
    safe_print("Чат-бот запущено! (Напишіть 'вихід' для завершення)")
    safe_print("=" * 50)

    # 3. Головний цикл програми
    while True:
        user_input = input("\nВи: ")

        if user_input.lower() in ["вихід", "exit", "quit", "q"]:
            safe_print("Бот: До зустрічі! Роботу завершено.")
            break

        if not user_input.strip():
            continue

        try:
            response = send_with_retry(chat, user_input, max_attempts=3)
            safe_print(f"Бот: {response.text}")
        except Exception as e:
            safe_print(format_error_for_user(e))


if __name__ == "__main__":
    main()