[简体中文](../zh/data.md)｜English

# Preparing Data

## Supported sources

Telegram and WhatsApp chats are supported today. Chats from other platforms can be imported in the generic CSV format, and more data sources are coming. The life portrait reads text messages only. The fine-tuned clone supports these message types:

| Platform | Text | Images | Voice | Video | Animated Emojis/Stickers | Links (Sharing) | Quote | Forward | Location | Files |
|----------|------|--------|-------|-------|-----------------|-----------------|-------|---------|----------|-------|
| Telegram | ✅ | ✅ | ❌ | ❌ | ⚠️ Converted to Emoji | ❌ | ❌ | ✅ | ✅ | ❌ |
| WhatsApp | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ⚠️ Full backup only | ❌ | ❌ |
| Discord | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |
| Slack | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |

## Telegram

Export with [Telegram Desktop](https://desktop.telegram.org/) in JSON format, in either of two ways:

- **Export a chat**: in a chat, open the menu in the top right corner and choose Export chat history. You can export several contacts. Group chats are not recommended.
- **Export your account**: open Settings > Advanced > Export Telegram data and tick personal chats.

### Import

- Web UI: on the Build portrait page, pick Telegram and drop the exported `ChatExport_*` or `DataExport_*` folders (or their zips) on the upload box. WeClone works out which sender is you, and an account export carries your ID. When it can't tell, it asks you.
- Command line: run `weclone-cli add-source <folders or zips>...`. When it can't tell which sender is you, it asks you, or you can give your name with `--me`.

On import:

- Only one-to-one chats are taken from an account export. Group chats exported one by one are imported as usual.
- Chats you never wrote a text message in are left out.
- A chat exported more than once is imported once.

### Fine-tuned clone

Put the exported `ChatExport_*` folders in `dataset/telegram/`, one folder per contact, and set these under `make_dataset_args` in `settings.jsonc`:

- `platform`: `telegram`
- `telegram_args.my_id`: your own Telegram user ID, which is the `from_id` of the messages you sent in `result.json`
- `language`: the main language of your chats, `zh` or `en`
- `include_type`: the message types used for fine-tuning, `["text"]` by default. Add `"image"` to fine-tune a multimodal model, and select Photos as a message type when exporting.

## WhatsApp

There are two ways to get your WhatsApp chats. Use either one or both:

- **Export a chat**: works on iPhone and Android, one chat at a time.
- **Full backup**: Android only, gives every one-to-one chat at once. The backup must be end-to-end encrypted with a 64-digit key.

### Export a chat

1. Open the chat in WhatsApp. On Android, tap the menu in the top right corner, then More > Export chat. On iPhone, tap the contact's name at the top, then Export Chat. Choose Without media: attachments are recorded by type only.
2. Copy the exported zip or txt file to your computer. There's no need to unzip it.

An exported chat doesn't mark which side is you. WeClone works it out from the other person's name in the file name, and asks you when it can't.

### Export a full backup (Android)

1. In WhatsApp, open Settings > Chats > Chat backup > End-to-end encrypted backup. When turning it on, choose Use 64-digit encryption key instead and write the key down. If it is already on with a password, turn it off and on again with a key.
2. Tap Back up and wait for it to finish.
3. Copy `Android/media/com.whatsapp/WhatsApp/Databases/msgstore.db.crypt15` from the phone to your computer.
4. The backup knows contacts by number only. To show their names, also export your phone's contacts as a `.vcf` file and import it with the backup.

Without end-to-end encryption the backup is `msgstore.db.crypt14`, whose key sits in a system folder of the phone that only root can read. WeClone does not support it yet, nor iPhone backups: export the chats one by one instead.

### Import

- Web UI: on the Build portrait page, pick WhatsApp and drop the files on the upload box, or click Choose files. A backup asks for its 64-digit key.
- Command line: run `weclone-cli add-source <files or folders>...`. A backup prompts for its key. When your name can't be told apart, it asks you to pick it. You can also give the key and your name with `--key` and `--me`.

On import:

- Only one-to-one chats are taken from a full backup. Group chats exported one by one are imported as usual.
- Chats you never wrote a text message in are left out.
- When a chat is both in the backup and exported on its own, the messages come from the backup and the name from the export.
- Times in the backup are converted to this computer's time zone. Exported chats keep the times shown on the phone.

### Fine-tuned clone

First turn the chats into generic CSV with `weclone-cli import-whatsapp <files or folders>...`. They are written to `dataset/whatsapp/`, or wherever `--output` points. Then set `csv_folder` under `make_dataset_args` in `settings.jsonc` to that folder, and leave `platform` as `chat`.

## Generic CSV format

Chats from other platforms can be converted to WeClone's generic CSV format, where each chat is a folder of CSV files named after the person you chatted with. See [Preparing Data](https://docs.weclone.love/en/docs/deploy/export-chat-history#generic-csv-format) on the docs site for the columns and folder layout.

### Import

- Web UI: on the Build portrait page, pick Generic CSV, then choose or drop the chat folders or their zips.
- Command line: run `weclone-cli add-source <folders or zips>...`.

### Fine-tuned clone

Put the chat folders in `dataset/csv/` and leave `platform` as `chat`.

## Managing sources

Each upload, and each run of `add-source`, adds a new source, kept under `dataset/sources/` and encrypted in encrypted mode. A portrait build reads all sources. When a chat is imported more than once, repeated messages count once.

**Data sources**, on the Build portrait page and in Settings, lists every source and marks the ones the portrait shown doesn't use yet with **Not in portrait**. They join it when you click **Update portrait** or run `weclone-cli build-profile`. On the command line, `weclone-cli list-sources` lists the sources with their IDs and marks the same ones.

Deleting a source removes its chats from this computer, and this can't be undone. In the web UI, click the delete button on the source's row. On the command line, run `weclone-cli remove-source <source ID>`. When you update the portrait, entries that came only from these chats go too. Sources can't be added or deleted while a portrait is building.
