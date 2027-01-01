[简体中文](../zh/profile.md)｜English

# Life Portrait and Assistants

## Build your life portrait

Put your chats in place as described in [Preparing data](data.md), choose a [model backend](installation.md#model-backend), then start the web UI from the project root:

```bash
weclone-cli server
```

Open http://127.0.0.1:5175, set a password and go to the Build portrait page. The home page leads there while you have no portrait, and later you reach it from Settings → Portrait versions. First choose what the portrait is for:

- Personal assistant: extracts the portrait and events.
- For an AI clone, Quick counts typing habits locally without calling a model. Standard and Full both extract your portrait, events and speaking style and require the [speaking style dependencies](installation.md#speaking-style-dependencies).

The page checks your setup and lists any missing settings with how to fix them. Telegram and WhatsApp chats, and chats in the generic CSV format, can be uploaded on this page, and each upload becomes a source, see [Preparing Data](data.md). The model backend is chosen on this page too, the API by default when the Codex CLI isn't installed. For the Codex CLI, set the model and reasoning effort. For an API, choose the provider, paste the key, test the connection and pick one of the models the endpoint lists; for a service not in the list, choose "Another OpenAI-compatible service" and enter its base URL. Saved choices also show under Model service on the Settings page and apply to later builds. Agree to send your chats to the model service and start the build. It runs in a background process, so closing the page doesn't stop it. The page shows the progress of each stage, and the top bar of other pages shows "Building n/N". The stages are:

1. Prepare the chat data: group text messages by contact and split them into sessions
2. Extract profile memories and event memories
3. Induce domains, then classify and summarize the memories, giving every fact a privacy level and a time scope
4. Group each domain's facts into topics and build the portrait hierarchy
5. Write the portrait summary
6. Extract speaking style (Standard and Full AI clones)

A build without speaking style counts your typing habits after step 1, for an AI clone to use. A clone's build at the Quick level ends there.

Standard selects up to 200 conversations for your portrait and events, favoring recent conversations where you wrote more. For speaking style, it separately samples up to 200 conversations by contact and month from the 365 days ending at your latest message. The two sets can overlap. Punctuation, message lengths and other typing habits are counted locally across all eligible conversations in that period.

Full uses all eligible conversations for your portrait, events and speaking style, with no limit on count or age. Long conversations can span multiple requests and short ones can share a request. One trial covers the portrait, events and speaking style. The estimate covers the remaining work, and the build reuses successful trial answers.

For APIs with known prices and usage reports, you can set a spending limit for this build. Leave it blank for no limit. The limit excludes the trial. WeClone reserves funds for each request and retry using the bundled price table. With a limit enabled, an unspecified completion length defaults to 8,192 tokens. The build stops if the next request would exceed the remaining budget or the service stops reporting valid usage. Your provider determines the actual charge.

| Option | Description |
|---|---|
| `--output-dir <dir>` | Result directory, which must be new. Defaults to a timestamped directory under `dataset/res_csv/agent/profile_runs/` |
| `--max-context-tokens <limit>` | Input token limit for memory organization and the hierarchy. Defaults to 95% of the model's context window, read from the model catalog for Codex and from `agent_distill_args.context_window` for the API, or 128000 when neither tells |
| `--level <level>` | Level of an AI clone: `quick`, `standard` or `full`, `full` by default |
| `--cost-limit-usd <amount>` | Spending limit for this API build in US dollars, for example `--cost-limit-usd 5` |
| `--reorganize` | Regroup domains from scratch, see [Update the portrait](#update-the-portrait) |
| `--yes` | Skip the confirmation to send, for scripts |

When the build finishes, the web UI opens the new portrait. Every version is listed under Settings → Portrait versions, where you can switch back at any time or delete the ones you no longer need, except the one shown. Only one build runs at a time.

Model answers are cached by input content in `dataset/res_csv/agent/llm_cache.sqlite`. After a failed or cancelled build, **Build again** reruns it in a new result directory and only the missing parts are requested. Delete the file to request everything again.

### Update the portrait

Once you have a portrait, the button on the Build portrait page becomes **Update portrait**, which builds again from all sources. The new build keeps the domains of the portrait shown and redoes only the parts that added or deleted chats touch. Parts that haven't changed send no requests to the model.

To divide the domains anew from your current chats, tick **Regroup domains from scratch** above the button, or pass `--reorganize` on the command line. Every memory is then organized again, and most reviewed memories will need another look.

### Build from the command line

```bash
weclone-cli add-source <files or folders>...   # add a source
weclone-cli list-sources                       # list the sources, marking those the portrait shown doesn't use
weclone-cli remove-source <source ID>          # delete a source
weclone-cli build-profile                      # build or update the portrait from all sources
```

See [Preparing Data](data.md) for how to export and add each kind of chat. `build-profile` asks what the portrait is for, or pass `--purpose assistant` or `--purpose clone`. It runs the same checks as the web page first and lists every problem before it exits. Then it shows the model backend and asks you to confirm. The result also shows up under Portrait versions in the web UI.

## Review in the web UI

```bash
weclone-cli server                    # serve the version picked on the web, else the newest run
weclone-cli server --run <result-dir> # serve a specific run for this start
weclone-cli server --demo en          # serve the bundled synthetic portrait and test chats in English
```

`--demo` gives a look at the web UI before you build your own portrait, and a place to try uploading chats, building and updating. Its data and settings are kept in a temporary directory that is removed on exit, apart from your own data. The model service settings are copied from your `settings.jsonc`, so a build there calls the model and costs as much as any other. The sign-in page shows the password, `demo`, so don't open the demo to others with `--host`.

Open http://127.0.0.1:5175 and sign in with the shared password (see [Security](security.md#password)). The web UI follows your browser's language, English or Chinese. The 中/EN switch in the top bar changes it:

| Page | Purpose |
|---|---|
| Portrait (`#/`) | Browse the portrait by domain and topic, adopt, edit or reject each fact, and see the chat each fact came from |
| Style (`#/style`) | View the speaking style extracted by a Standard or Full AI clone build |
| Portrait summary (`#/summary`) | Generate and approve a summary per domain and privacy level, and copy them for a personal assistant |
| Assistants (`#/assistant`) | Choose the level and domains assistants can read, and generate their token |
| Bots (`#/bots`) | Generate the token chat bots call the clone with. See [Chat bots](chatbot.md) |
| AI clone (`#/clone`) | Create and try your AI clone, and manage contacts, rules and waiting replies. See [AI clone](clone.md). To connect it to chat apps, see [Connect the AI clone](chatbot.md#connect-the-ai-clone) |
| Build portrait (`#/build`) | Check the setup, add or delete chat sources, build or update the portrait and follow its progress. Switch versions under Settings → Portrait versions |

Every fact except rejected ones is used for portrait summaries, assistants and the clone, including facts still pending review. A fact you edit or add counts as adopted once saved.

Reviews are saved in `.weclone/conclusions.sqlite3` and follow the portrait rather than one version of it. After an update, facts whose content hasn't changed keep their review. Facts whose content changed are marked **Changed** and go back to pending review. For one you edited, the new wording shows below it, and **Use new version** switches to it. **New in this build** under the review status lists the facts this build added. Deleting a portrait version keeps your reviews.

## Connect personal assistants

Claude Code, Codex, dots, Muse, Grok Bot and other personal assistants can use your life portrait through MCP or their memory.

### Read over MCP

1. Approve the summaries you want to share on the Portrait summary page. A summary you edit counts as approved once saved. Assistants only get approved summaries. After an update, a summary you edited isn't replaced: the newly generated one shows below it, and **Use new summary** switches to it.
2. On the Assistants page, choose the privacy level and the domains to share, then generate a token.
3. Run the commands shown on the page for Claude Code or Codex. All assistants share this one token. Changes to the level and domains apply from their next call.

Assistants connect over MCP to `http://127.0.0.1:5175/mcp` and get two read-only tools:

- `weclone_profile`: returns the approved domain summaries.
- `weclone_search`: finds portrait entries by keyword or domain, including entries still pending review and excluding rejected ones.

Keep `weclone-cli server` running while assistants use it. In encrypted mode, also turn on **Allow assistants to read** on the Assistants page for a chosen time. Turn it on again when the time is up or after the server restarts. Every call is recorded in `.weclone/assistant_calls.sqlite3`.

### Copy the portrait summary

Cloud assistants such as dots, Muse and Grok Bot can't reach MCP on your computer, so keep the portrait summary in their memory. Choose a privacy level on the Portrait summary page, copy the export text in one click and paste it into the assistant's memory import or custom instructions, or send it to the assistant and ask it to remember. The text holds approved summaries only. What you paste can't be taken back, so read it over before copying.

> [!WARNING]
> At the **All** level, private and sensitive entries also go to the cloud model behind the assistant.
