from typing import cast

import click
import httpx
from openai import OpenAIError
from tqdm import tqdm

from weclone.core.inference import OpenAICompatibleClient, RetryPolicy
from weclone.utils.config import create_config_by_arg_type, load_base_config
from weclone.utils.config_models import WCInferConfig
from weclone.utils.secure_storage import SecurityError, lock, read_json, unlock, write_text

SERVER_URL = "http://127.0.0.1:8005"


def _authenticate_server(client: OpenAICompatibleClient) -> None:
    password = click.prompt("输入网页与数据读写共用密码", hide_input=True)
    try:
        unlock(password)
        response = httpx.post(
            SERVER_URL + "/api/auth/login",
            json={"password": password},
            headers={"X-WeClone-Request": "1"},
            timeout=45,
            trust_env=False,
        )
    except SecurityError as exc:
        raise click.ClickException(str(exc)) from None
    except httpx.HTTPError:
        raise click.ClickException(
            "无法连接网页服务，请先启动 weclone-cli server --inference --port 8005。"
        ) from None
    finally:
        del password

    if response.status_code != 200:
        raise click.ClickException(f"网页鉴权失败（HTTP {response.status_code}），未发送评估聊天内容。")
    cookie = "; ".join(f"{name}={value}" for name, value in response.cookies.items())
    if not cookie:
        raise click.ClickException("网页登录未返回会话，无法执行评估。")
    client.client = client.client.with_options(default_headers={"Cookie": cookie, "X-WeClone-Request": "1"})
    try:
        # The first authenticated /v1 request also loads the model.
        models = client.client.models.list(timeout=600)
    except OpenAIError as exc:
        raise click.ClickException(
            f"无法加载本地模型，请检查 weclone-cli server --inference --port 8005 的运行日志。{exc}"
        ) from None
    if not models.data:
        raise click.ClickException("本地推理服务没有可用模型，请检查服务端的模型配置。")
    client.model = models.data[0].id


def main():
    config = load_base_config()
    system = cast(WCInferConfig, create_config_by_arg_type("web_demo", config)).default_system
    client = OpenAICompatibleClient(
        api_key="local",
        base_url=SERVER_URL + "/v1",
        retry_policy=RetryPolicy(max_retries=2, base_delay=0.5, max_delay=8),
    )
    try:
        _authenticate_server(client)
        test_list = read_json(config.test_model_args.test_data_path, import_plaintext=True)["questions"]
        results = []
        for questions in tqdm(test_list, desc=" Testing..."):
            messages = [{"role": "system", "content": system}]
            for question in questions:
                messages.append({"role": "user", "content": question})
                response = client.chat(messages, max_tokens=50, timeout=600)
                if not response.ok:
                    raise click.ClickException(f"本地模型回复失败。{response.error}")
                messages.append({"role": "assistant", "content": str(response.text).replace("\n ", "")})
            results.append("\n".join(message["content"] for message in messages[1:]))

        output = write_text("test_result-my.txt", "\n\n".join(results))
        click.echo(f"测试结果已保存到 {output}")
    finally:
        client.close()
        lock()


if __name__ == "__main__":
    main()
