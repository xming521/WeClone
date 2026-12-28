[简体中文](../zh/security.md)｜English

# Security

## What leaves your machine

- Building the life portrait: during extraction, organization and summaries, chat content is sent to the model service you configured (Codex or an API). WeClone tells you and asks you to confirm before it starts. Model answers are cached locally, so content already extracted is not sent again.
- Assistant access: the entries an assistant reads go to the model service behind it. At the **All** level this includes private and sensitive entries.
- AI clone: when replying, portrait entries relevant to the current contact and your chat messages with them are sent to the model service you configured (Codex or an API). A contact's **Relationship** limits the portrait entries the clone can see and mention, while your chat messages with that contact are not limited by privacy level. During the nightly tidy-up, the day's new chats are also sent to it.
- Fine-tuned clone: training and inference run on your machine. When building training data with online LLM cleaning (`online_llm_clear`) or image-to-text (`vision_api`) turned on, the matching content is sent to the configured API.

## Storage modes

Set this in `settings.jsonc`:

```json
"security_args": {
    "storage_mode": "encrypted"
}
```

- `encrypted`: the template default. Chat data and everything derived from it (the chat snapshot, portrait, reviews, training data and fine-tuned model) are stored encrypted, in files ending in `.enc`. Encrypted mode does not support distributed training yet.
- `plaintext`: stored as plain files. Older configurations without `security_args` use plaintext.

The storage mode is fixed at first initialization. To switch modes, regenerate all data from the original chats in a new output directory. Original chats and any plaintext exports you make are not managed by WeClone, so protect them yourself. Chats uploaded on the web are stored in the current mode.

## Password

Set a shared password on the first task or the first web visit. It signs you in to the web UI, and in encrypted mode it also unlocks data for command-line tasks.

```bash
weclone-cli decrypt --input <encrypted-file> --output <new-plaintext-file>  # export plaintext
weclone-cli security-change-password                                       # requires the old password, keeps data
weclone-cli server-reset-password                                          # reset a forgotten password
```

Encrypted data cannot be recovered without the password. After a reset, regenerate data from the original chats in a new output directory. The contact IDs and the model answer cache shared by all runs start over too, and AI clones have to be created again.

## Keys and tokens

The `.weclone/` directory holds the data key encrypted with your password (`manifest.json`), the assistant and bot token records (`assistant.sqlite3`, `bots.sqlite3`), the web UI's sign-in sessions and settings (`web.sqlite3`), and your AI clone's chats and imported portrait (`harness/`). Encrypted data cannot be read without it, so keep it and back it up.

- Both tokens are stored only as hashes and shown once when generated. If you lose one, generate a new one.
- The bot token together with `bots.sqlite3` decrypts all data, so keep it as safe as the password. It survives a password change. After a password reset, generate it again.
- In encrypted mode, creating an AI clone saves the data key in your system account's configuration folder (`~/.config/weclone/keys/` on Linux, `~/Library/Application Support/weclone/keys/` on macOS, `%APPDATA%\weclone\keys\` on Windows), so the clone keeps working while you are signed out and after a server restart. Someone who only has the data folder still can't open your data, but anyone who can read this account's files can decrypt all of it. Changing the password doesn't affect the saved key. If you delete it, the clone resumes after the next server restart only once you sign in to the web UI, which saves the key again.
- In encrypted mode, a portrait build started on the web gets the data key of your sign-in and holds it until the build ends or is cancelled, even after you sign out. The password can't be reset while a build runs.

## Request logs

Requests WeClone sends to model services are logged in `logs/llm_audit/`. Encrypted mode logs only metadata, such as timing, token usage and the number of samples and characters in each request, never the content of requests or replies. Plaintext mode logs full requests and replies.

In encrypted mode, the run log and the build log also leave out all text. They keep the time, level, code location, error type and counts such as chats, windows, requests and failures, which is enough to look into cost and run time.
