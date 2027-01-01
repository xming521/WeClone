<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://docs.weclone.love/img/banner-dark.webp">
  <img alt="WeClone" src="https://docs.weclone.love/img/banner-light.webp">
</picture>

<h3 align="center">Open-source Infrastructure for AI Twins</h3>
<p align="center">AI that feels more human. Clones that sound more like you. Assistants that know you better.</p>

<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/xming521/WeClone?style=for-the-badge&logo=github&label=Stars&logoColor=white&color=ffda65)](https://github.com/xming521/WeClone/stargazers)
[![GitHub release](https://img.shields.io/github/v/release/xming521/WeClone?style=for-the-badge&logo=github&label=Release&logoColor=white&color=06d094)](https://github.com/xming521/WeClone/releases)
[![Telegram](https://img.shields.io/badge/Telegram-2CA5E0?style=for-the-badge&logo=telegram&logoColor=white)](https://t.me/+JEdak4m0XEQ3NGNl)
[![Twitter](https://img.shields.io/badge/Twitter-@weclone567-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/weclone567)
[![小红书](https://img.shields.io/badge/WeClone-FE2C55?style=for-the-badge&logo=xiaohongshu&logoColor=white)](https://www.xiaohongshu.com/user/profile/628109730000000021029de4)
<a href="https://qm.qq.com/cgi-bin/qm/qr?k=wNdgbOVT6oFOJ2wlMLsolUXErW9ESLpk&jump_from=webapi&authKey=z/reOp6YLyvR4Tl2k2nYMsLoMC3w9/99ucgKMX0oRGlxDV/WbYnvq2QxODoIkfxn" target="_blank" style="text-decoration: none;">
  <img src="https://img.shields.io/badge/QQ群-708067078-12B7F5?style=for-the-badge&logo=qq&logoColor=white" alt="WeClone①" title="WeClone①">
</a>


<a href="https://hellogithub.com/repository/12ab209b56cb4cfd885c8cfd4cfdd53e" target="_blank"><img src="https://abroad.hellogithub.com/v1/widgets/recommend.svg?rid=12ab209b56cb4cfd885c8cfd4cfdd53e&claim_uid=RThlPDoGrFvdMY5" alt="Featured｜HelloGitHub" style="width: 150px; height: 28px;" /></a>
<a href="https://trendshift.io/repositories/13759" target="_blank"><img src="https://trendshift.io/api/badge/repositories/13759" alt="xming521%2FWeClone | Trendshift" style="width: 220px; height: 50px;" /></a>
</div>

<p align="center">
  <a href="https://github.com/xming521/WeClone/blob/master/README_zh.md" target="_blank">简体中文</a>｜
  English｜
  <a href="https://www.weclone.love/" target="_blank"> Project Homepage </a> ｜
  <a href="https://docs.weclone.love/en/docs/introduce/what-is-weclone" target="_blank"> Documentation </a> 
</p>

**WeClone provides open-source infrastructure for building AI twins.** Use your chat history to fine-tune a language model for your own AI twin, or run one purely through APIs with **WeClone Harness**, with no training or GPU.

<a href="https://docs.weclone.love/img/screenshots/atlas-light-en.webp">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://docs.weclone.love/img/screenshots/atlas-dark-en.webp">
    <img alt="Life portrait in the web UI" src="https://docs.weclone.love/img/screenshots/atlas-light-en.webp">
  </picture>
</a>

## ✨ Core Features

- 🤖 **WeClone Harness**: an API-driven AI clone that needs no training or GPU. Using a Codex plan or any OpenAI-compatible API, a large model replies from your life portrait, speaking style, memories, and chats with that contact. Supports trial chats in the web UI, chat apps through AstrBot, per-contact relationship and reply settings, rules, and nightly memory updates.
- 🎭 **Fine-tuned clone**: fine-tune an LLM on your chat history for AI that feels more human. Deploy it to Telegram, Discord, Slack, Feishu and more through AstrBot or LangBot. Training data is filtered for personal information.
- 🗺️ **Interactive life portrait**: your background, goals, preferences and recent updates, drawn from your chats and organized by domain and topic, from work and family to health. Every fact traces back to its source and can be reviewed and edited. Extraction runs through Codex or any OpenAI-compatible API.
- 🧠 **Connect personal assistants**: Claude Code, Codex, dots, Muse, Grok Bot and other personal assistants use your portrait through MCP or their memory. You choose which domains and privacy levels they get.
- 🗣️ **Speaking style analysis**: 179 style features in ten categories, covering vocabulary, syntax, tone, emotion, rhetoric and conversational rhythm.
- 🔒 **Privacy first**: encrypted local storage by default, a privacy level on every fact, and full control over what is exported and shared.

| | [WeClone Harness](docs/en/clone.md) | [Fine-tuned clone](docs/en/finetune.md) |
|---|---|---|
| **How it works** | A large model writes replies from your life portrait, speaking style and memories | An open model is fine-tuned on your chats with LoRA |
| **What it needs** | A Codex plan or any OpenAI-compatible API | An NVIDIA GPU, about 16GB of VRAM for the default model |
| **Your data** | Relevant portrait entries and chats are sent to the model service | Training and inference run on your machine |
| **Where it chats** | Web UI, AstrBot | AstrBot, LangBot |

<a href="https://docs.weclone.love/img/architecture/overview-light-en.webp">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://docs.weclone.love/img/architecture/overview-compact-dark-en.webp">
    <img alt="WeClone feature overview" src="https://docs.weclone.love/img/architecture/overview-compact-light-en.webp">
  </picture>
</a>

> [!NOTE]
> The portrait and its extraction prompts are currently in Chinese, and English chats have not been tested yet. The web UI is available in English and Chinese.

## 🌱 The Idea Behind WeClone Harness

A language model runs only when a message arrives and has no experiences between calls, so when a friend asks "what's up?", it can only make something up. WeClone Harness is designed around a clone that keeps living the way its owner does. The individual core, memory continuity and the life-world shape its life at this moment, that life shapes how it talks to people, and each conversation writes back to its life and memory.

<a href="https://docs.weclone.love/img/architecture/harness-light-en.webp">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://docs.weclone.love/img/architecture/harness-dark-en.webp">
    <img alt="WeClone Harness concept diagram" src="https://docs.weclone.love/img/architecture/harness-light-en.webp">
  </picture>
</a>

## 🪪 AI Clone Transparency

Before a WeClone Harness clone messages a contact for the first time, it says by default that it is an AI.

**Think you may be talking to an AI?** Try this:

1. **Send the passphrase**: send `weclone` on its own. A WeClone clone, fine-tuned ones included, answers right away that an AI clone replies in this chat. This answer cannot be turned off.
2. **Ask for lists**: if you get no such answer, work a few everyday questions that ask for a list into the chat, such as "What can replace butter in baking? List a few and explain what each works best for." Most of the time, an AI gives itself away right there. Collect about 5 long replies and paste them together into an [AI text detector](https://huggingface.co/spaces/yuchuantian/AIGC_text_detector).

See [AI clone transparency](docs/en/clone.md#ai-clone-transparency).

## 📰 Recent Updates

- [26/12/22] WeClone Harness: an API-driven AI clone with no training or GPU needed. A large model replies using your life portrait, speaking style, and memories, with trial chats, per-contact relationship and reply settings, and nightly memory tidy-ups in the web UI. It connects to chat apps through AstrBot
- [26/12/05] WhatsApp added as a data source, from chats exported on the phone or a full Android backup. WhatsApp and Telegram chats can be uploaded in the web UI
- [26/11/03] Life portrait: `build-profile` extracts, organizes and summarizes your portrait in one command, ready for fact-by-fact review in the web UI
- [26/11/03] Assistant access: Claude Code, Codex and other personal assistants read your portrait over MCP
- [26/11/03] Encrypted storage by default, and token access for chat bots
- [25/07/10] Telegram added as a data source
- [25/06/05] Fine-tuning on image data

## 📥 Supported Data Sources

The life portrait reads text messages only. The table shows the message types the fine-tuned clone supports. See [Preparing data](docs/en/data.md) for exporting and setup.

| Platform | Text | Images | Voice | Video | Animated Emojis/Stickers | Links (Sharing) | Quote | Forward | Location | Files |
|----------|------|--------|-------|-------|-----------------|-----------------|-------|---------|----------|-------|
| Telegram | ✅ | ✅ | ❌ | ❌ | ⚠️ Converted to Emoji | ❌ | ❌ | ✅ | ✅ | ❌ |
| WhatsApp | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ⚠️ Full backup only | ❌ | ❌ |
| Discord | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |
| Slack | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |

Chats from other platforms can be converted to WeClone's generic CSV format and placed in `dataset/csv/`. See [Preparing Data](https://docs.weclone.love/en/docs/deploy/export-chat-history#generic-csv-format) on the docs site for the format.

## 🚀 Quick Start

### 1. Install

Python 3.12 is required. [uv](https://docs.astral.sh/uv/) is recommended:

```bash
git clone https://github.com/xming521/WeClone.git && cd WeClone
uv venv .venv --python=3.12
source .venv/bin/activate   # Windows: .venv\Scripts\activate
uv pip install -e .
```

All settings live in `settings.jsonc`, which the first `weclone-cli` command copies from `settings.template.jsonc`. The base install is enough to build your portrait and connect personal assistants. By default the portrait is extracted through the [Codex CLI](https://github.com/openai/codex), which must be installed and signed in. Any OpenAI-compatible API works as well, see [Installation and configuration](docs/en/installation.md).

### 2. Prepare your data

Telegram and WhatsApp chats are supported today. Export Telegram chats as JSON with Telegram Desktop. For WhatsApp, export chats one by one on your phone or use a full Android backup. Then upload them on the Build portrait page of the web UI. Chats from other platforms can be uploaded after converting them to the generic CSV format. See [Preparing data](docs/en/data.md) for how to export them and how to read them from the command line.

### 3. Build your portrait and connect personal assistants

```bash
weclone-cli server
```

Open http://127.0.0.1:5175, set a password, and build your portrait on the Build portrait page, which checks the setup and shows the progress. Then review your portrait fact by fact, approve the summaries on the Portrait summary page, then generate a token on the Assistants page and run the commands it shows for Claude Code or Codex. You can also copy the export text on the Portrait summary page into an assistant's memory. See [Life portrait and assistants](docs/en/profile.md).

### 4. Start an AI clone with WeClone Harness

Purely API-driven, with no training or GPU needed. Your clone calls a large model through a Codex plan or any OpenAI-compatible API. Configure the model on the Build portrait page or under Model service on the Settings page.

```bash
weclone-cli server
```

1. Open http://127.0.0.1:5175, go to the Build portrait page, choose **AI clone** as the purpose, and pick a level. **Quick** makes no model calls and is ready to chat in about a minute. **Standard** uses up to 200 conversations for your portrait and events and samples up to 200 for your speaking style. **Full** uses all eligible conversations for both. Standard and Full require the [speaking style dependencies](docs/en/installation.md#speaking-style-dependencies). You can raise the level later without calling the model again for parts already processed.
2. When the build finishes, click **Create your AI clone** on the completion page, or go to the AI clone page, enter a **Name**, and click **Create clone**.
3. On the **Chats** tab, click **New trial chat** to test replies, set each contact's **Relationship** and **Replies** mode, and handle waiting replies on the **To do** tab.
4. On the **Channels** tab, click **Add channel** and **Download the AstrBot plugin**, then connect chat apps through AstrBot. See [Connect the AI clone](docs/en/chatbot.md#connect-the-ai-clone).

For everything else, see [AI clone](docs/en/clone.md).

### 5. Fine-tune a clone

An NVIDIA GPU is required. The default Qwen2.5-7B-Instruct with LoRA needs about 16GB of VRAM. Install the dependencies and download the model as described in [Fine-tuned clone](docs/en/finetune.md), then run:

```bash
weclone-cli make-dataset                     # build training data, filtering personal information
weclone-cli train-sft                        # LoRA fine-tuning
weclone-cli server --inference --port 8005   # OpenAI-compatible API
```

Connect the trained clone to chat platforms through AstrBot or LangBot, see [Chat bots](docs/en/chatbot.md).

## 🔒 Privacy and Security

- **Model services during extraction**: while building your portrait, chat content is sent to the model service you configured, after you confirm. Content already extracted is read from a local cache and not sent again.
- **Model services during AI clone replies**: with WeClone Harness, replying sends portrait entries relevant to the current contact and your chat messages with them to the model service you configured (Codex or an API). During the nightly tidy-up, the day's new chats are also sent. A contact's **Relationship** limits the portrait entries the clone can see and mention, while your chat messages with that contact are not limited by privacy level.
- **Encrypted by default**: the chat snapshot, portrait, training data and fine-tuned model are stored encrypted on your machine, with one password shared by the web UI and the command line.
- **Access on your terms**: every fact carries a privacy level (public, normal, private, sensitive), and you set in the web UI which domains assistants can read and up to which level.
- **Training data filtering**: Microsoft Presidio and your own blocked words remove personal information before fine-tuning, though 100% detection is not guaranteed.

See [Security](docs/en/security.md).

## 🏗️ Architecture

<details>
<summary>Show the architecture diagram: the modules, the data flow and the files each step writes. Click it for the full-size image.</summary>

<a href="https://docs.weclone.love/img/architecture/architecture-light-en.webp">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://docs.weclone.love/img/architecture/architecture-dark-en.webp">
    <img alt="WeClone architecture and implementation" src="https://docs.weclone.love/img/architecture/architecture-light-en.webp">
  </picture>
</a>

</details>

## 📚 Documentation

| Document | Covers |
|---|---|
| [Installation and configuration](docs/en/installation.md) | What to install, model backend, speaking style and fine-tuning dependencies |
| [Preparing data](docs/en/data.md) | Supported sources, Telegram and WhatsApp export, generic CSV format |
| [Life portrait and assistants](docs/en/profile.md) | build-profile, web review, portrait summary, MCP |
| [AI clone](docs/en/clone.md) | WeClone Harness: start and create, reply model, trial chats, contact settings and To do |
| [Fine-tuned clone](docs/en/finetune.md) | Hardware, model download, training data, training and inference |
| [Chat bots](docs/en/chatbot.md) | Bot token, AstrBot, LangBot, connecting the AI clone |
| [Security](docs/en/security.md) | Storage modes, password, keys and tokens, request logs |

Full tutorials, configuration reference and FAQ are on the [documentation site](https://docs.weclone.love/en/).

## 📌 Roadmap

- [x] Life portrait: extraction, review and portrait summary
- [x] Long-term memory for personal assistants, over MCP or the portrait summary
- [x] WeClone Harness: API-driven AI clone using your portrait, memories and speaking style
- [x] Connect the AI clone to chat apps through AstrBot
- [ ] Support more data sources
- [ ] Richer context: including contextual conversations, chat participant information, time, etc.
- [ ] Multimodal support: image support already implemented
- [ ] Data augmentation

## 💬 Troubleshooting

- See the [official FAQ](https://docs.weclone.love/en/docs/introduce/FAQ).
- Join the Telegram group linked at the top of this page.

## ❤️ Contributing

Issues and pull requests are welcome, and so is help reviewing PRs. Please discuss new features in an issue first. See the [contributing guide](docs/CONTRIBUTING.md#english) for the development environment, tests and frontend builds.

## 🙏 Acknowledgments

Thanks to BUPT VCIS Lab for its support, and to the following code contributors and other community members for their contributions.

<a href="https://github.com/xming521/WeClone/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=xming521/WeClone" />
</a>

This project also benefits from excellent open source projects such as [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [AstrBot](https://github.com/AstrBotDevs/AstrBot), [LangBot](https://github.com/RockChinQ/LangBot), and others.

[![Powered by DartNode](https://dartnode.com/branding/DN-Open-Source-sm.png)](https://dartnode.com "Powered by DartNode - Free VPS for Open Source")


## ⚠️ Disclaimer
> [!IMPORTANT]
> This project is intended for learning and research. Assess the risks yourself before using it in production or offering it as a service.

<details>
<summary>Click to view the disclaimer terms</summary>

- **Provided as is**: the project comes without warranties of any kind. The authors are not liable for any direct or indirect loss arising from its use and do not commit to ongoing maintenance or support.
- **Data and consent**: chat history contains other people's messages. Make sure that collecting and using the data complies with local laws and that the people involved have consented.
- **Portrait extraction by LLMs**: while your portrait is built, chat content, including the other side's messages, is sent to the model service you configured and handled under that service's data policy. Choose a provider you trust and check its data retention and training terms. Leave chats you don't want sent out of the data directory.
- **Portrait content**: the portrait collects and infers personal information about you, touches on the people around you, and may include sensitive topics such as health or relationships. Keep result directories and exported files safe, and review the portrait before giving assistants access.
- **Model output**: portraits, summaries and clone replies are generated by models. They may be inaccurate and do not represent the real views of you or anyone else.
- **AI disclosure**: when a clone talks to other people, make clear that it is an AI so that no one mistakes it for a real person.
- **Lawful use**: do not use this project for any unlawful purpose.

This disclaimer may be revised as the project evolves.

</details>

## ⭐ Star History
> [!TIP] 
> If this project is helpful to you, or if you are interested in the future development of this project, please give the project a Star, thank you 

<div align="center">

[![Star History Chart](https://star-history.dera.page/svg?repos=xming521/WeClone&type=Date)](https://star-history.dera.page/#xming521/WeClone&Date)

</div>


<div align="center"> We clone, soul and all. </div>
