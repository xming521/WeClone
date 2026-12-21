import sys
from pathlib import Path

from weclone.server.api_service import inference_runtime
from weclone.utils import secure_storage as secure
from weclone.utils.tools import dict_to_argv


def _create_demo(config):
    from llamafactory.webui.interface import create_web_demo

    # LLaMA Factory's web demo reads its model arguments exclusively from argv.
    original = sys.argv
    try:
        sys.argv = [original[0], *dict_to_argv(config)]
        return create_web_demo()
    finally:
        sys.argv = original


def main():
    with inference_runtime() as config:
        options = {}
        if secure.is_encrypted_mode():
            generation = secure.get_generation()

            def authenticate(username, password):
                return (
                    username == "weclone"
                    and secure.get_generation() == generation
                    and secure.check_password(password)
                )

            paths = [config["model_name_or_path"], *(config.get("adapter_name_or_path") or "").split(",")]
            options = {
                "auth": authenticate,
                "auth_message": "用户名填 weclone，密码用 WeClone 共用密码。",
                "blocked_paths": [str(Path(path).resolve()) for path in paths if path],
            }
        demo = _create_demo(config)
        demo.queue()
        demo.launch(server_name="127.0.0.1", share=False, inbrowser=True, **options)


if __name__ == "__main__":
    main()
