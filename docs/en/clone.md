[简体中文](../zh/clone.md)｜English

# AI Clone

The AI clone runs on WeClone Harness, purely through APIs. It replies using a large model, your life portrait and your speaking style, with no training or GPU. For a clone that trains a local model on a GPU, see [Fine-tuned clone](finetune.md).

## Start and create

Start with a build as described in [Life portrait and assistants](profile.md). Choose **AI clone** as the purpose, then a level: **Quick** is ready to chat in about a minute but knows little about your life, **Standard** builds a portrait from part of your chats, and **Full** reads every chat and extracts your speaking style too (install the [speaking style dependencies](installation.md#speaking-style-dependencies) first; the web page lists the install commands you still need). You can go up a level at any time without asking the model again for the parts already processed. A portrait built for **Personal assistant** also works for creating a clone, though without speaking style.

Start the server from the project root:

```bash
weclone-cli server
```

Open http://127.0.0.1:5175 in your browser and go to the AI clone page (`#/clone`). Keep the server running so your clone can reply; you don't need to stay signed in to the web UI. Your clone stops when you close the terminal or the computer sleeps, and catches up on unanswered messages once it is back. On Linux and macOS, start it with `nohup weclone-cli server > weclone.log 2>&1 &` to keep it running after you close the terminal. In encrypted mode, creating a clone saves the data key on this computer (see [Security](security.md#keys-and-tokens)).

On your first visit, enter a **Name** (who your clone chats as, usually your name or nickname) and click **Create clone**. This imports the portrait shown on the Portrait page, or the latest **Quick** build while you have no portrait. After you update or switch portraits, a notice appears at the top of the AI clone page. Click **Update your clone's portrait** so your clone switches to the new one from its next reply. When a build with the **AI clone** purpose finishes, you can also click **Create your AI clone** or **Update your clone's portrait** right there. On the command line, run `weclone-cli import-profile`.

## Reply model

Replies and the nightly tidy-up use the model you choose under Model service on the web Settings page, the same settings that building your portrait uses: Codex CLI runs on your local Codex subscription, API calls the endpoint you filled in, and the model, thinking effort and other options carry over (see [Model backend](installation.md#model-backend)). Saved changes take effect from the next reply with no restart needed.

With Codex, your login needs to be stored in Codex's `auth.json`. Your clone's usage counts toward your Codex plan, and a higher thinking effort makes replies slower.

## Manage your clone

Once your clone is created, the AI clone page has four tabs:

| Tab | Purpose |
|---|---|
| To do | View and handle replies waiting for you, including **Draft**, **Check first**, **Handed to you** and **Couldn't reply** items |
| Chats | Start a **Trial chat**, view each contact's messages, adjust settings and manage **What your clone remembers** |
| Channels | Manage the chat accounts your clone sends and receives messages on, their tokens and **Reply pace** |
| Settings | Change the clone's **Name**, write **Rules for your clone** and click **Update portrait** after updating your portrait |

### Trial chats

On the **Chats** tab, click **New trial chat**, enter a **Name** and click **Start trial chat** to chat with your clone as that person. You can pick someone under **Contact in your chat history** so your clone draws on your past chats with them, or leave it as **None**. Trial chats are not limited by **Replies**, so each reply appears directly on the page once written.

### Contact settings

Select any contact on the **Chats** tab to adjust three settings for them:

- **Relationship**: sets the privacy level of portrait entries your clone may share with this person. Your past chats with them are not limited by privacy level.
- **Replies** (for contacts on a channel): choose **Reply on its own**, **Show me first** or **Don't reply**. With **Show me first**, the clone's replies wait on the **To do** tab until you approve them. When you switch from **Don't reply** to one of the other two, your clone answers the messages they sent within the last day that have no reply yet.
- **Contact in your chat history**: links the conversation to a contact from your portrait so your clone draws on your past chats with them.

Contacts linked to someone in your chat history default to **Someone you know** and **Show me first**. Unlinked contacts default to **Stranger** and **Don't reply**. Each **Relationship** level shares these portrait privacy levels:

| Relationship | Portrait privacy levels your clone may share |
|---|---|
| Stranger | Public |
| Someone you know | Public, Normal |
| Someone close | Public, Normal, Private |
| Myself | Public, Normal, Private, Sensitive (all) |

### Reply pace and To do

By default, your clone replies at the **Like you, after a little while** pace and waits until the other person has stopped sending messages. If they send another message before the reply goes out, your clone rewrites it with the new messages included, then sends the lines one by one at your usual speed.

Four kinds of replies wait on the **To do** tab instead of going out right away:

- **Draft**: replies written for contacts set to **Show me first**. Drafts skip the reply pace and are written as soon as the other person stops sending messages.
- **Handed to you**: messages the clone passes to you when something urgent comes up, when your **Rules for your clone** say you should answer yourself, or when it can't answer without making things up and a vague reply would cause trouble. Until you handle it, your clone does not reply to that contact.
- **Check first**: replies that quote the wording of your rules so you can check them before they go out.
- **Couldn't reply**: the model call still failed after several tries, or the message couldn't be sent.

On the **To do** tab, you can edit or write a reply (each line goes as one message) and click **Send**, or choose **Have the clone rewrite it** or **Don't reply**. If they send another message while you are editing, your clone rewrites the draft and what you typed is kept.

### Rules and nightly memories

Under **Rules for your clone** on the **Settings** tab, you can write general instructions (up to 400 characters), such as how to handle requests to borrow money, checking your schedule before agreeing to plans, or which topics to pass to you. These rules are used in chats with every contact, so leave out anything you want to keep from some people.

Each night during the hours you usually sleep, your clone goes over the day's chats and notes down details about each contact under **What your clone remembers**, below the chat with that contact, for use in later chats. You can delete any entry that is wrong or no longer needed. Your time zone defaults to the computer's local time zone and can be set in `harness_args.timezone` in `settings.jsonc`. To turn off nightly memory extraction, set `harness_args.memory.online_extraction` to `false`.

### Channels

A channel is a chat account your clone sends and receives messages on. A plugin on your bot platform connects to it with the channel's **Address** and **Token**. On the **Channels** tab, click **Add channel** to get a token, which is shown only once, pick a **Reply pace** (**Like you, after a little while** or **Right away**), and **Regenerate token** or **Turn off channel** at any time. Turning off a channel cancels unsent replies and drafts while keeping existing chats.

Before your clone's first message to a contact, it sends one saying that it is an AI. It says so once more after you switch a contact from **Show me first** to **Reply on its own**. To leave that out, uncheck **Say it is AI at the start of a chat** on the channel. A contact your clone can reply to who sends just `weclone` gets a fixed answer right away, saying that an AI clone replies in this chat. This answer cannot be turned off. These messages do not go through the model and are in Chinese or English, whichever the chat is in.

> [!NOTE]
> Chat apps connect through AstrBot for now. See [Connect the AI clone](chatbot.md#connect-the-ai-clone) for the steps.

## Privacy and storage

When your clone replies, it sends portrait entries relevant to the current contact along with your chat messages to your model service, where the provider handles them under its data policy. During the nightly tidy-up, the day's new chats are also sent to the model service. A contact's **Relationship** limits the portrait entries your clone can see and mention, while your chat messages with that contact are not limited by privacy level.

Your clone's chats and imported portrait are stored in `.weclone/harness/` (configurable through `harness_args.data_dir`), encrypted or in plaintext according to your storage mode. See [Security](security.md).

> [!IMPORTANT]
> Clone replies are generated by a model and may be inaccurate. When a clone talks to other people, make clear that it is an AI so no one mistakes it for a real person. See the [disclaimer](../../README.md#%EF%B8%8F-disclaimer).
