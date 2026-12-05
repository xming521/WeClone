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
- Command line: put the exported `ChatExport_*` folders in `dataset/telegram/`, one folder per contact, and set these under `make_dataset_args` in `settings.jsonc`:
   - `platform`: `telegram`
   - `telegram_args.my_id`: your own Telegram user ID, which is the `from_id` of the messages you sent in `result.json`
   - `language`: the main language of your chats, `zh` or `en`
   - `include_type`: the message types used for fine-tuning, `["text"]` by default. Add `"image"` to fine-tune a multimodal model, and select Photos as a message type when exporting.

On import from the web UI:

- Only one-to-one chats are taken from an account export. Group chats exported one by one are imported as usual.
- Chats you never wrote a text message in are left out.
- A chat exported more than once is imported once.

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
- Command line: run `weclone-cli import-whatsapp <files or folders>...`. The chats are written to `dataset/whatsapp/`, or wherever `--output` points. Then build with `weclone-cli build-profile --csv-folder dataset/whatsapp`. A backup prompts for its key. When your name can't be told apart, you are asked to pick it, or you can give it with `--me`.

On import:

- Only one-to-one chats are taken from a full backup. Group chats exported one by one are imported as usual.
- Chats you never wrote a text message in are left out.
- When a chat is both in the backup and exported on its own, the messages come from the backup and the name from the export.
- Times in the backup are converted to this computer's time zone. Exported chats keep the times shown on the phone.

## Generic CSV format

Chats from other platforms can be converted to WeClone's generic CSV format and placed in `dataset/csv/`, with `platform` left as `chat`. You can also upload them on the Build portrait page of the web UI: pick Generic CSV, then choose or drop chat folders or zips, where each chat is a folder of CSV files named after the person you chatted with. Uploaded chats are kept apart in `dataset/uploaded/` whatever `platform` is set to, and in encrypted mode they are stored encrypted. Each upload replaces the chats uploaded before from the same source (WhatsApp, Telegram or CSV). A build started from the web reads only the uploaded chats, never the ones set up in `settings.jsonc`. See [Preparing Data](https://docs.weclone.love/en/docs/deploy/export-chat-history#generic-csv-format) on the docs site for the columns and folder layout.
