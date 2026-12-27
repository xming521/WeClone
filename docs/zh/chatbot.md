简体中文｜[English](../en/chatbot.md)

# 接入聊天机器人

机器人平台通过 `/v1` 下的 OpenAI 兼容接口调用[微调好的分身](finetune.md)。不用微调的 AI 分身见[接入 AI 分身](#接入-ai-分身)。

| 平台 | 部署支持 |
|------|------|
| 个人微信 | ✅（基于 **openclaw-weixin**） |
| Telegram | ✅ |
| WhatsApp | 🚧 |
| Discord | ✅ |
| Slack | ✅ |

## 启动服务并生成令牌

1. 启动服务：
   ```bash
   weclone-cli server --inference --port 8005
   ```
   机器人平台用 Docker 部署时加上 `--host 172.17.0.1`（宿主机在 Docker 网络中的地址），否则容器访问不到服务。
2. 打开网页的「机器人接入」页（`#/bots`）生成令牌，页面上会给出 API Base URL 和 API Key。
   - 所有机器人共用这一个令牌，服务重启后仍然有效。重新生成或停用后，旧令牌立即失效。
   - 令牌要像密码一样保管，见[数据安全](security.md#密钥与令牌)。

对方单独发送 `weclone` 时，服务会直接回答这个聊天由 WeClone 微调分身自动回复。建议在机器人平台设置欢迎语，提前告诉对方这是 AI。

## AstrBot

[AstrBot](https://github.com/AstrBotDevs/AstrBot) 是易上手的多平台 LLM 聊天机器人及开发框架，支持 Telegram、飞书等平台。

1. 部署 AstrBot，并在 AstrBot 中部署消息平台。
2. 按上一节启动服务并生成令牌。
3. 在 AstrBot 中新增服务提供商，类型选择 OpenAI。API Base URL 根据 AstrBot 的部署方式填写（例如 Docker 部署时可能为 `http://172.17.0.1:8005/v1`），模型填写 `gpt-3.5-turbo`，API Key 填生成的令牌。
4. 微调后的模型不支持工具调用。请先在消息平台发送 `/tool off_all` 关掉默认的工具，否则看不到微调后的效果。
5. 根据微调时使用的 `default_system`，在 AstrBot 中设置系统提示词。

> [!IMPORTANT]
> 检查 api_service 的日志，尽量保证大模型服务的请求参数和微调时一致，并关闭所有工具插件。

## LangBot

[LangBot](https://github.com/langbot-app/LangBot) 是开源的 LLM 机器人平台，可以接入全球多种即时通信平台。

1. [部署 LangBot](https://docs.langbot.app/zh/insight/guide)，并在 LangBot 中添加一个机器人。
2. 按上一节启动服务并生成令牌。
3. 在模型页添加新模型：名称填 `gpt-3.5-turbo`，供应商选择 OpenAI，请求 URL 填 WeClone 的地址（连接方式参考 [LangBot 文档](https://docs.langbot.app/zh/workshop/network-details)），API Key 填生成的令牌。
4. 在流水线配置中选择刚才添加的模型，或修改提示词配置。

带截图的步骤见文档站的 [AstrBot](https://docs.weclone.love/zh/docs/chatbot/AstrBot) 和 [LangBot](https://docs.weclone.love/zh/docs/chatbot/LangBot) 页面。

## 接入 AI 分身

AI 分身不需要微调和 GPU，用画像、语言风格和设置页里选的模型回复。它和本页前面的微调分身相互独立，不走 `/v1`，也不用「机器人接入」页（`#/bots`）。

目前支持 AstrBot 4.10.4 及以上版本。接入前，先在 AstrBot 里配好要用的机器人（消息平台）。

1. 启动服务：
   ```bash
   weclone-cli server
   ```
   默认端口为 5175。AstrBot 用 Docker 运行时：
   - Linux 上加上 `--host 172.17.0.1` 启动，并用 http://172.17.0.1:5175 打开网页，页面给出的连接地址就能直接用。
   - Docker Desktop（macOS、Windows）照常启动，后面填写连接地址时把里面的 `127.0.0.1` 换成 `host.docker.internal`。
2. 打开网页的「AI 分身」页（`#/clone`），第一次进入时按页面提示创建分身。
3. 在「渠道」标签点「添加渠道」，页面会给出连接地址和令牌，令牌只显示一次。再点「下载 AstrBot 插件」，得到 `astrbot_plugin_weclone.zip`。
4. 在 AstrBot 的插件页选择从文件安装，上传 `astrbot_plugin_weclone.zip`。
5. 打开插件设置，添加一个渠道，填写连接地址、令牌和机器人 ID。机器人 ID 在 AstrBot 的机器人页可以看到，只有一个机器人时留空即可。保存后，WeClone 的「渠道」标签会显示「已连接」。
6. 有人给机器人发私聊后，会出现在「对话」标签。新联系人的回复方式默认是「不回复」，需要改成「先给我看」（回复先进入「待处理」，确认后才发）或「自动回复」，改完后分身会接着回对方最近一天内发来的消息。在「聊天记录里的联系人」里选中对应的人，分身会参考以前的聊天。

### 使用说明

- 一个机器人对应一个渠道。需要接入多个机器人时，在 WeClone 里添加多个渠道，并在插件设置里各加一条。
- 已连接的机器人收到私聊时，只有分身会回复，AstrBot 自身的模型、指令和其他插件不再回复这些私聊。群聊和其他机器人不受影响。
- 分身只发文字。收到图片、语音或表情时，分身只知道对方发了这类消息，看不到内容。AstrBot 开启语音转文字后，语音按文字处理。
- WeClone 没有运行时，插件会暂存收到的消息，连上后再补交，分身按原来的时间理解这些消息。AstrBot 重启后，暂存的消息会丢失。
- 微信公众号、企业微信智能机器人和微信客服不允许随时主动发消息。这类平台上，分身会在收到消息时立刻回复，把几条回复合成一条发出，错过的消息不会补回。
- 个人微信扫码后得到的是一个单独的机器人。好友发到你微信号的消息不会转给分身，所以分身不能替你回复微信好友。
- 重新安装新版插件前，要先在 AstrBot 里卸载旧版。
- 同一个渠道同时只能有一个 AstrBot 连接。
