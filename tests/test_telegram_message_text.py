from weclone.data.chat_parsers.telegram_parser import TelegramChatParser


def test_preserve_literal_escaped_quotes():
    parser = TelegramChatParser(my_user_id=None)
    escaped = r'print(\"hello\")'
    assert parser.extract_text_content(escaped) == escaped
    assert parser.extract_text_content(["code: ", {"type": "code", "text": escaped}]) == "code: " + escaped
