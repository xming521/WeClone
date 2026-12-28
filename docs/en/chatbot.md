[简体中文](../zh/chatbot.md)｜English

# Chat Bots

Bot platforms call the [fine-tuned clone](finetune.md) through the OpenAI-compatible API under `/v1`. For the AI clone, which needs no fine-tuning, see [Connect the AI clone](#connect-the-ai-clone).

| Platform | Deployment Support |
|----------|--------------------|
| Telegram | ✅ |
| WhatsApp | 🚧 |
| WeChat (Personal Account) | ✅ (Based on **openclaw-weixin**) |
| Discord | ✅ |
| Slack | ✅ |

## Start the server and generate a token

1. Start the server:
   ```bash
   weclone-cli server --inference --port 8005
   ```
   If the bot platform runs in Docker, add `--host 172.17.0.1` (the host's address on the Docker network) so the container can reach the server.
2. Open the Bots page (`#/bots`) in the web UI and generate a token. The page shows the API Base URL and API Key.
   - All bots share this one token, and it keeps working across server restarts. Regenerating or withdrawing it stops the old one at once.
   - Keep the token as safe as the password, see [Security](security.md#keys-and-tokens).

When someone sends just `weclone`, the server answers that a WeClone fine-tuned clone replies in this chat. We recommend setting a welcome message on the bot platform that tells people it is an AI.

## AstrBot

[AstrBot](https://github.com/AstrBotDevs/AstrBot) is an easy-to-use multi-platform LLM chatbot and development framework. It supports Discord, Telegram, Slack, Feishu and other platforms.

1. Deploy AstrBot and connect your messaging platforms in it.
2. Start the server and generate a token as described above.
3. Add a service provider in AstrBot with the OpenAI type. Fill in the API Base URL according to how AstrBot is deployed (with Docker it may be `http://172.17.0.1:8005/v1`), set the model to `gpt-3.5-turbo`, and use the token as the API Key.
4. The fine-tuned model does not support tool calling. Send `/tool off_all` on the messaging platform to turn off the default tools, otherwise the fine-tuned behavior will not show.
5. Set the system prompt in AstrBot to the `default_system` used during fine-tuning.

> [!IMPORTANT]
> Check the api_service logs to keep the request parameters as close as possible to those used during fine-tuning, and turn off all tool plugins.

## LangBot

[LangBot](https://github.com/langbot-app/LangBot) is an open-source LLM chatbot platform that connects to instant messaging platforms around the world.

1. [Deploy LangBot](https://docs.langbot.app/en/insight/guide) and add a bot (Discord, Telegram, Slack, Lark and others) in it.
2. Start the server and generate a token as described above.
3. Add a model on the model page: name it `gpt-3.5-turbo`, choose OpenAI as the provider, set the request URL to WeClone's address (see the [LangBot documentation](https://docs.langbot.app/en/workshop/network-details) for connection details), and use the token as the API Key.
4. Select the new model in the pipeline configuration, or adjust the prompt configuration.

See the [AstrBot](https://docs.weclone.love/en/docs/chatbot/AstrBot) and [LangBot](https://docs.weclone.love/en/docs/chatbot/LangBot) pages on the docs site for illustrated steps.

## Connect the AI clone

The AI clone needs no fine-tuning or GPU and replies using your portrait, speaking style and the model chosen on the Settings page. It is separate from the fine-tuned clone above and does not use `/v1` or the Bots page (`#/bots`).

WeClone currently supports AstrBot 4.10.4 and later. Set up the bot (messaging platform) you want to use in AstrBot first.

1. Start the server:
   ```bash
   weclone-cli server
   ```
   The default port is 5175. If AstrBot runs in Docker:
   - On Linux, start the server with `--host 172.17.0.1` and open http://172.17.0.1:5175 in your browser so the connection address shown on the page works directly.
   - On Docker Desktop (macOS and Windows), start the server as usual and replace `127.0.0.1` with `host.docker.internal` in the connection address.
2. Open the AI clone page (`#/clone`) in the web UI. On your first visit, follow the prompts on the page to create a clone.
3. On the **Channels** tab, click **Add channel** to get a connection address and token. The token is shown only once. Then click **Download the AstrBot plugin** to save `astrbot_plugin_weclone.zip`.
4. On AstrBot's plugins page, choose to install from a file and upload `astrbot_plugin_weclone.zip`.
5. Open the plugin settings, add a channel and enter the connection address, token and bot ID. You can find the bot ID on AstrBot's bots page, or leave it blank if you only have one bot. After saving, the **Channels** tab in WeClone shows **Connected**.
6. Once someone sends the bot a private message, they appear on the **Chats** tab. New contacts default to **Don't reply**. Change the reply mode to **Show me first** (replies go to **To do** and are sent only after you confirm) or **Reply on its own**, and the clone then answers what they sent within the last day. Select the matching person in **Contact in your chat history** so the clone refers to your past chats.

### Notes

- Each bot maps to one channel. To connect multiple bots, add a channel in WeClone for each one and add a matching entry in the plugin settings.
- When a connected bot receives a private message, only the clone replies. AstrBot's own model, commands and other plugins do not reply to those private messages. Group chats and other bots are not affected.
- The clone sends text only. When someone sends an image, voice message or sticker, the clone knows what type of message arrived but cannot see the content. If speech-to-text is enabled in AstrBot, voice messages are handled as text.
- While WeClone is not running, the plugin holds incoming messages and delivers them after reconnecting. The clone understands them using the time they were originally sent. Held messages are lost if AstrBot restarts.
- WeChat Official Accounts, WeCom smart bots and WeChat Customer Service do not allow bots to send proactive messages at any time. On these platforms, the clone replies immediately when a message arrives and combines multiple replies into one message. Messages it misses are not answered later.
- Scanning the code with a personal WeChat account gives you a separate bot. Messages that friends send to your own WeChat account do not reach the clone, so it cannot reply to your WeChat friends for you.
- Uninstall the old plugin in AstrBot before installing a new version.
- Only one AstrBot can connect to a channel at a time.
