简体中文｜[English](../en/data.md)

# 准备数据

## 支持的数据源

目前支持 Telegram 和 WhatsApp 聊天记录，其他平台可以转换成通用 CSV 格式导入，更多数据源持续接入中。人生画像只读取文字消息，微调分身支持的消息类型如下：

| 平台 | 文字 | 图片 | 语音 | 视频 | 动画表情 | 链接（分享） | 引用 | 转发 | 位置 | 文件 |
|------|------|------|------|------|----------|-----------|------|------|------|------|
| Telegram | ✅ | ✅ | ❌ | ❌ | ⚠️ 转为 Emoji | ❌ | ❌ | ✅ | ✅ | ❌ |
| WhatsApp | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ⚠️ 仅完整备份 | ❌ | ❌ |
| Discord | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |
| Slack | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |

## Telegram

用 [Telegram Desktop](https://desktop.telegram.org/) 导出，格式选 JSON，有两种导法：

- **导出单个聊天**：在聊天界面点右上角菜单，选「导出聊天记录」。可以导出多个联系人，不建议使用群聊记录。
- **导出整个账号**：打开「设置」→「高级」→「导出 Telegram 数据」，勾选个人聊天。

### 导入

- 网页：在「构建画像」页选 Telegram，把导出的 `ChatExport_*` 或 `DataExport_*` 文件夹（或它们的 zip）拖进上传框。WeClone 会认出哪个发送者是你，整个账号的导出自带你的 ID；认不出来时请你选。
- 命令行：把导出的 `ChatExport_*` 文件夹都放进 `dataset/telegram/`，每个联系人一个文件夹，再在 `settings.jsonc` 的 `make_dataset_args` 中设置：
   - `platform`：改为 `telegram`
   - `telegram_args.my_id`：你自己的 Telegram 用户 ID，即 `result.json` 中你发出的消息的 `from_id`
   - `language`：聊天常用语言，`zh` 或 `en`
   - `include_type`：微调使用的消息类型，默认 `["text"]`，微调多模态模型时加上 `"image"`，导出时消息类型也要选照片

网页导入时：

- 整个账号的导出只导入单聊，单独导出的群聊照常导入。
- 你没发过文字的聊天不导入。
- 同一个聊天导出了多次时，只算一个。

## WhatsApp

WhatsApp 的聊天记录有两种拿法，可以只用一种，也可以一起用：

- **单个聊天导出**：iPhone 和 Android 都能用，一次导出一个聊天。
- **完整备份**：只支持 Android，一次拿到所有单聊。备份要开启端到端加密，并使用 64 位密钥。

### 导出单个聊天

1. 在 WhatsApp 里打开聊天。Android 点右上角菜单 →「更多」→「导出聊天」；iPhone 点顶部的联系人名字，再点「导出聊天」。选「不附加媒体」即可，附件只记类型，不读内容。
2. 把导出的 zip 或 txt 传到电脑上，不用解压。

导出的聊天不标哪边是你。WeClone 先从文件名里的对方名字推断，推断不出来时请你选。

### 导出完整备份（Android）

1. 在 WhatsApp 里打开「设置」→「聊天」→「聊天备份」→「端到端加密备份」。开启时选「改用 64 位加密密钥」，把密钥记下来。已经用密码开启的，先关掉，再用密钥重新开启。
2. 点「备份」，等它完成。
3. 把手机上的 `Android/media/com.whatsapp/WhatsApp/Databases/msgstore.db.crypt15` 复制到电脑。
4. 备份里的联系人只有号码。想显示名字，再从手机通讯录导出一个 `.vcf` 文件，和备份一起导入。

没开端到端加密时，备份文件是 `msgstore.db.crypt14`，它的密钥存在手机的系统目录里，要 root 才能取出，WeClone 暂不支持。iPhone 的备份也暂不支持，请用单个聊天导出。

### 导入

- 网页：在「构建画像」页选 WhatsApp，把这些文件拖进上传框，或者点「选择文件」。上传了备份会要你填 64 位密钥。
- 命令行：运行 `weclone-cli import-whatsapp <文件或文件夹>...`，聊天写到 `dataset/whatsapp/`，可以用 `--output` 换位置。之后用 `weclone-cli build-profile --csv-folder dataset/whatsapp` 构建。有备份时会提示输入密钥；分不出哪个名字是你时会让你选，也可以用 `--me` 直接指定。

导入时：

- 完整备份只导入单聊，单独导出的群聊照常导入。
- 你没发过文字的聊天不导入。
- 同一个聊天既在备份里、又单独导出过时，消息用备份里的，名字用导出里的。
- 备份里的时间按这台电脑的时区换算，导出的聊天保留手机上显示的时间。

## 通用 CSV 格式

其他平台的聊天记录可以转换成 WeClone 的通用 CSV 格式，放进 `dataset/csv/`，并保持 `platform` 为 `chat`。也可以在网页的「构建画像」页选「通用 CSV」上传：选择或拖入聊天文件夹或 zip，每个聊天是一个放着 CSV 的文件夹，以聊天对象命名。上传的聊天单独保存在 `dataset/uploaded/`，不看 `platform` 设置，加密模式下加密保存。每次上传只替换之前从同一来源（WhatsApp、Telegram 或 CSV）上传的聊天。网页构建只读上传的聊天，不读 `settings.jsonc` 里配置的聊天。CSV 的列和目录结构见文档站的[准备数据](https://docs.weclone.love/zh/docs/deploy/export-chat-history#%E9%80%9A%E7%94%A8-csv-%E6%A0%BC%E5%BC%8F)。
