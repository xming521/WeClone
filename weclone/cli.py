import contextlib
import functools
import os
import shutil
import sys
from pathlib import Path
from typing import cast

import click
import pyjson5
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from weclone.data.agent.build_levels import LEVELS, STANDARD_SESSIONS
from weclone.utils.config import load_config
from weclone.utils.config_models import CliArgs
from weclone.utils.log import capture_output, configure_log_level_from_config, logger

cli_config: CliArgs | None = None

try:
    import tomllib  # type: ignore Python 3.11+
except ImportError:
    import tomli as tomllib


def clear_argv(func):
    """
    Decorator: Clear sys.argv before calling the decorated function, keeping only the script name. Restore original sys.argv after calling.
    Used to prevent arguments from being parsed by Hugging Face HfArgumentParser causing ValueError.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        original_argv = sys.argv.copy()
        sys.argv = [original_argv[0]]  # Keep only script name
        try:
            return func(*args, **kwargs)
        finally:
            sys.argv = original_argv  # Restore original sys.argv

    return wrapper


def with_community_info(func):
    """
    Decorator: Show community info before executing the command
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        show_community_info()
        return func(*args, **kwargs)

    return wrapper


def apply_common_decorators(capture_output_enabled=False):
    """
    A unified decorator for applications
    """

    def decorator(original_cmd_func):
        @functools.wraps(original_cmd_func)
        def new_runtime_wrapper(*args, **kwargs):
            if cli_config and cli_config.full_log:
                return capture_output(original_cmd_func)(*args, **kwargs)
            else:
                return original_cmd_func(*args, **kwargs)

        func_with_clear_argv = clear_argv(new_runtime_wrapper)

        return functools.wraps(original_cmd_func)(func_with_clear_argv)

    return decorator


@click.group(invoke_without_command=True)
@click.option(
    "--config-path",
    default=None,
    help="Specify config file path, or set WECLONE_CONFIG_PATH environment variable",
)
@click.pass_context
def cli(ctx, config_path):
    """WeClone: AI that feels more human. Clones that sound more like you. Assistants that know you better."""
    # Only show community info when no subcommand is invoked
    if ctx.invoked_subcommand is None:
        show_community_info()
        click.echo(ctx.get_help())
        return

    if config_path:
        os.environ["WECLONE_CONFIG_PATH"] = config_path
        logger.info(f"Config file path set to: {config_path}")

    _check_project_root()
    _create_settings()
    from weclone.utils import secure_storage as secure

    secure.configure(config_path)
    ctx.call_on_close(secure.lock)
    if ctx.invoked_subcommand in {
        "dev",
        "server",
        "server-reset-password",
        "security-init",
        "security-change-password",
        "decrypt",
    }:
        return
    _check_versions()
    global cli_config
    cli_config = cast(CliArgs, load_config(arg_type="cli_args"))

    configure_log_level_from_config()
    if ctx.invoked_subcommand not in {"version", "test-model"}:
        try:
            if secure.configure()["explicit"]:
                secure.ensure_initialized()
            secure.ensure_unlocked()
        except secure.SecurityError as exc:
            raise click.ClickException(str(exc)) from None


@cli.command("make-dataset", help="Process chat history CSV files to generate Q&A pair datasets.")
@with_community_info
@apply_common_decorators()
def qa_generator():
    """Process chat history CSV files to generate Q&A pair datasets."""
    from weclone.data.qa_generator import DataProcessor

    processor = DataProcessor()
    processor.main()


@cli.command(
    "distill-style",
    help="Extract speaking style from a chat snapshot, such as the people directory of a build-profile run.",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    add_help_option=False,
)
@click.pass_context
def distill_style(ctx: click.Context):
    from weclone.data.agent.distill_style.run import main

    config_path = ctx.parent.params.get("config_path") if ctx.parent else None
    argv = ["--settings", str(config_path)] if config_path else []
    main(argv + ctx.args)


@cli.command(
    "build-profile",
    help="Build the life portrait from the chats of every source (see add-source): prepare the chats, extract and "
    "organize memories, then build the portrait. For a clone, also extract speaking style.",
)
@click.option(
    "--purpose",
    type=click.Choice(["assistant", "clone"]),
    help="assistant: for personal assistants, extracts the portrait and events. clone: for a clone. Asked "
    "interactively when omitted.",
)
@click.option(
    "--level",
    type=click.Choice(LEVELS),
    help="How much a clone's build reads. quick: no portrait, only the chats and your typing habits, in about "
    f"a minute. standard: up to {STANDARD_SESSIONS} chats for the portrait and events, and up to "
    f"{STANDARD_SESSIONS} for speaking style. full: all eligible chats for both. Standard and full require "
    "the ltp package and LTP model. Defaults to full.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    help="Result directory for this run; defaults to a new timestamped directory under "
    "dataset/res_csv/agent/profile_runs.",
)
@click.option(
    "--max-context-tokens",
    type=click.IntRange(min=1),
    help="Input token limit for memory organization and the portrait; defaults to the Codex context length, "
    "required for API models.",
)
@click.option(
    "--reorganize",
    is_flag=True,
    help="Divide the domains anew and organize every memory again, instead of updating the portrait shown now. "
    "Most reviewed memories will need another look.",
)
@click.option(
    "--yes", is_flag=True, help="Skip the confirmation that chat content goes to the model service."
)
@click.option(
    "--cost-limit-usd",
    type=click.FloatRange(min=0, min_open=True),
    help="Maximum estimated API spend in US dollars for this build. Requires a priced model and usage reports.",
)
@click.option(
    "--cutoff",
    type=click.DateTime(),
    help="Build from the messages before this time only, such as 2026-06-01, to replay the chats after it.",
)
@apply_common_decorators()
def build_profile(
    purpose: str | None,
    level: str | None,
    output_dir: Path | None,
    max_context_tokens: int | None,
    reorganize: bool,
    yes: bool,
    cost_limit_usd: float | None,
    cutoff,
):
    from weclone.data.agent.profile_pipeline import run

    if purpose is None:
        click.echo("1. 给个人助手用\n2. AI 分身")
        choice = click.prompt("请选择用途", type=click.Choice(["1", "2"]), default="1")
        purpose = "clone" if choice == "2" else "assistant"
        if purpose == "clone" and level is None:
            click.echo(
                "1. 快速：直接用聊天记录聊天，模仿你打字的习惯，构建不调用模型\n"
                f"2. 标准：精选最多 {STANDARD_SESSIONS} 段整理画像和事件，抽样最多 {STANDARD_SESSIONS} 段学习说话方式\n"
                "3. 完整：用全部有效聊天整理画像和事件、学习说话方式\n"
                "标准和完整档都需要 ltp 包和 LTP 模型"
            )
            choice = click.prompt("请选择分身的强度", type=click.Choice(["1", "2", "3"]), default="1")
            level = LEVELS[int(choice) - 1]
    if purpose == "assistant" and level not in (None, "full"):
        raise click.UsageError("--level 只用于 AI 分身（--purpose clone）。")
    config_path = Path(os.environ.get("WECLONE_CONFIG_PATH", "settings.jsonc"))
    try:
        result = run(
            purpose=purpose,
            level=level or "full",
            output_dir=output_dir,
            config_path=config_path,
            max_context_tokens=max_context_tokens,
            confirmed=yes,
            reorganize=reorganize,
            cutoff=cutoff,
            cost_limit_usd=cost_limit_usd,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{'分身的数据已就绪' if level == 'quick' else '画像生成完成'}：{result}")
    if cutoff is None:
        click.echo("要让 AI 分身用上，运行 weclone-cli import-profile。")


@cli.command(
    "import-whatsapp",
    help="Turn WhatsApp chats into chats in the generic CSV format for make-dataset: chats exported on the phone "
    "(.txt or .zip), an Android backup (msgstore.db.crypt15) with its 64-digit key, and the phone's address book "
    "(.vcf) for contact names. PATHS are files or folders holding them.",
)
@click.argument("paths", nargs=-1, required=True, type=click.Path(path_type=Path, exists=True))
@click.option(
    "--output",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path("dataset/whatsapp"),
    show_default=True,
    help="Folder the chats are written into, one folder per chat.",
)
@click.option("--me", help="Your name in the exported chats, when they don't tell it themselves.")
@apply_common_decorators()
def import_whatsapp(paths: tuple[Path, ...], output: Path, me: str | None):
    from weclone.data import chat_csv
    from weclone.data.chat_parsers import whatsapp

    files = []
    for path in paths:
        found = sorted(path.rglob("*")) if path.is_dir() else [path]
        # Named from the folder given, whose name may be the only name a chat has.
        files += [
            (str(file.relative_to(path.parent)), file)
            for file in found
            if file.is_file() and (whatsapp.is_source(file.name) or file.suffix.lower() == ".zip")
        ]
    key = None
    while True:
        try:
            imported = whatsapp.read(files, key=key, owner=me)
            break
        except whatsapp.KeyMissing:
            key = click.prompt("WhatsApp 备份的 64 位密钥", hide_input=True)
        except whatsapp.KeyWrong:
            raise click.ClickException(
                "解不开这个 WhatsApp 备份：64 位密钥不对，或者备份是用密码加密的"
            ) from None
        except whatsapp.OwnerUnknown as exc:
            click.echo("聊天记录里分不出哪个名字是你：")
            for index, name in enumerate(exc.names, start=1):
                click.echo(f"{index}. {name}")
            choice = click.prompt("请选择你的名字", type=click.IntRange(1, len(exc.names)))
            me = exc.names[choice - 1]
        except (ValueError, RuntimeError) as exc:
            raise click.ClickException(f"读不了这些 WhatsApp 记录：{exc}") from exc
    if not imported.chats:
        raise click.ClickException("没有可导入的聊天：群聊和你没发过文字的聊天不导入")
    chat_csv.write_chats(imported.chats, output, whatsapp.CSV_NAME)
    skipped = f"，跳过 {imported.skipped} 个群聊或你没发过文字的聊天" if imported.skipped else ""
    click.echo(f"导入了 {len(imported.chats)} 个聊天{skipped}：{output}")
    click.echo(
        f"make-dataset 读取 settings.jsonc 里 make_dataset_args 的 csv_folder，要用这些聊天就把它改成 {output}"
    )


# Sources stay as they are while a build reads them.
SOURCES_BUSY = "有一次画像构建正在运行，等它结束或取消后再改动来源。"


@contextlib.contextmanager
def _sources_locked():
    """The build lock, held while a source is added or removed, so no build starts on half of it."""
    from filelock import Timeout

    from weclone.data.agent.profile_pipeline import build_lock

    lock = build_lock()
    try:
        # A server polling the lock holds it for a moment.
        lock.acquire(timeout=5)
    except Timeout:
        raise click.ClickException(SOURCES_BUSY) from None
    try:
        yield
    finally:
        lock.release()


def _source_line(source: dict, used: set[str] | None) -> str:
    from weclone.data import sources

    span = (
        f"{source['first_at'][:7]} 至 {source['last_at'][:7]}"
        if source["first_at"] and source["last_at"]
        else "没有消息"
    )
    name = "演示数据" if source.get("demo") else sources.LABELS[source["type"]]
    line = f"{source['id']}  {name}  {source['chats']} 个聊天  {span}"
    return line if used is None or source["id"] in used else f"{line}  未加入画像"


@cli.command(
    "add-source",
    help="Add chats as a new source of the portrait: chats in the generic CSV format (a folder of CSV files per "
    "chat), WhatsApp's exported chats (.txt or .zip), Android backup (msgstore.db.crypt15) and address book (.vcf), "
    "or Telegram Desktop's exports (result.json). PATHS are files, folders or zips of one of these sources; the "
    "source is told from the files.",
)
@click.argument("paths", nargs=-1, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--key", help="The 64-digit key of a WhatsApp backup; asked for when needed.")
@click.option(
    "--me", help="Your name in the chats, when they don't tell it themselves; asked for when needed."
)
@apply_common_decorators()
def add_source(paths: tuple[Path, ...], key: str | None, me: str | None):
    import shutil

    from weclone.data import sources
    from weclone.data.agent.profile_pipeline import build_running

    # Before the files are read, which can take minutes for a backup.
    if build_running():
        raise click.ClickException(SOURCES_BUSY)
    staging = sources.new_staging()
    folder = None
    try:
        try:
            if not sources.stage_paths(list(paths), staging):
                raise click.ClickException("没有找到聊天记录")
            while folder is None:
                try:
                    folder = sources.prepare(staging, whatsapp_key=key, whatsapp_owner=me, telegram_owner=me)
                except sources.SourceError as exc:
                    if exc.code == "whatsapp_key_missing":
                        key = click.prompt("WhatsApp 备份的 64 位密钥", hide_input=True)
                    elif exc.code in ("whatsapp_owner_unknown", "telegram_owner_unknown"):
                        names = exc.params["names"]
                        click.echo("聊天记录里分不出哪个名字是你：")
                        for index, name in enumerate(names, start=1):
                            click.echo(f"{index}. {name}")
                        me = names[click.prompt("请选择你的名字", type=click.IntRange(1, len(names))) - 1]
                    else:
                        raise
        except sources.SourceError as exc:
            raise click.ClickException(exc.message) from None
        with _sources_locked():
            source = sources.place(folder)
    finally:
        for left in (staging, folder):
            if left is not None:
                shutil.rmtree(left, ignore_errors=True)
    skipped = f"，跳过 {source['skipped']} 个群聊或你没发过文字的聊天" if source["skipped"] else ""
    click.echo(f"添加了来源 {source['id']}：{source['chats']} 个聊天{skipped}")
    click.echo("下一步：weclone-cli build-profile，用全部来源构建画像")


@cli.command("list-sources", help="List the sources the portrait is built from, oldest first.")
@apply_common_decorators()
def list_sources():
    from weclone.data import sources
    from weclone.data.agent import chat_snapshot
    from weclone.data.agent.profile_pipeline import shown_run

    found = sources.list_sources()
    if not found:
        click.echo("还没有添加聊天记录，用 weclone-cli add-source 添加。")
        return
    shown = shown_run()
    used = chat_snapshot.run_sources(shown) if shown is not None else None
    for source in found:
        click.echo(_source_line(source, used))


@cli.command(
    "remove-source",
    help="Delete a source and its chats from this computer. The next build of the portrait leaves them out.",
)
@click.argument("source_id")
@apply_common_decorators()
def remove_source(source_id: str):
    from weclone.data import sources

    folder = sources.find(source_id)
    if folder is None:
        raise click.ClickException(f"没有这个来源：{source_id}，用 weclone-cli list-sources 查看来源")
    with _sources_locked():
        sources.remove(folder)
    click.echo(f"删除了来源 {source_id}")


@cli.command(
    "deep-insights",
    help="Infer from a built portrait what no fact says: implicit facts about who you are, your situation and "
    "abilities, and deep insights that sum up what kind of person you are.",
)
@click.option(
    "--run",
    "run_dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help="build-profile result directory; defaults to the one the web page shows.",
)
@click.option(
    "--max-context-tokens",
    type=click.IntRange(min=1),
    help="Input token limit; defaults to the Codex context length, required for API models.",
)
@apply_common_decorators()
def deep_insights(run_dir: Path | None, max_context_tokens: int | None):
    from weclone.data.agent import profile_pipeline
    from weclone.server.deep_insights import OUTPUT_NAME, build_insights

    run_dir = run_dir or profile_pipeline.shown_run()
    if run_dir is None:
        raise click.ClickException("没有找到画像，请先运行 build-profile")
    if not profile_pipeline.run_complete(run_dir):
        raise click.ClickException(f"{run_dir} 不是这个版本的 WeClone 构建的画像，请重新构建")
    try:
        result = build_insights(run_dir, max_context_tokens)
    except (OSError, ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    output = (run_dir / profile_pipeline.PROFILE_FILE).parent / OUTPUT_NAME
    click.echo(
        f"隐含事实 {len(result['implicit_facts'])} 条，深度洞察 {len(result['insights'])} 条：{output}"
    )


@cli.command("train-sft", help="Fine-tune the model using prepared datasets.")
@apply_common_decorators()
def train_sft():
    """Fine-tune the model using prepared datasets."""
    from weclone.train.train_sft import main as train_sft_main

    train_sft_main()


@cli.command("train-pt", help="Continue pre-training the model using prepared text datasets.")
@apply_common_decorators()
def train_pt():
    """Continue pre-training the model using prepared text datasets."""
    from weclone.train.train_pt import main as train_pt_main

    train_pt_main()


@cli.command("webchat-demo", help="Launch Web UI for interactive testing with fine-tuned model.")
@apply_common_decorators()
def web_demo():
    """Launch Web UI for interactive testing with fine-tuned model."""
    from weclone.eval.web_demo import main as web_demo_main

    web_demo_main()


# TODO Add evaluation functionality @cli.command("eval-model", help="Evaluate using validation set split from training data.")
@apply_common_decorators()
def eval_model():
    """Evaluate using validation set split from training data."""
    from weclone.eval.eval_model import main as evaluate_main

    evaluate_main()


@cli.command("test-model", help="Test model with common chat questions.")
@apply_common_decorators()
def test_model():
    """Test model with common chat questions."""
    from weclone.eval.test_model import main as test_main

    test_main()


@cli.command(
    "server-reset-password",
    help="Reset the shared password. Existing encrypted data becomes unreadable and must be regenerated "
    "from the original chats.",
)
def server_reset_password():
    from weclone.data.agent.profile_pipeline import build_running
    from weclone.utils import secure_storage as secure

    if build_running():
        raise click.ClickException("有一次画像构建正在运行，等它结束或取消后再重置密码。")
    click.confirm("重置后旧密文无法用新密码读取，必须重新处理全部聊天数据。继续？", abort=True)
    password = click.prompt("设置新的共用密码", hide_input=True, confirmation_prompt=True)
    try:
        secure.reset_password(password)
    except secure.SecurityError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo("密码已重置。旧文件保留；请使用新输出目录从原始聊天完整重新生成。")


@cli.command(
    "security-init",
    help="Fix the storage mode from settings.jsonc and set the password shared by the web UI and file access.",
)
def security_init():
    from weclone.utils import secure_storage as secure

    if secure.is_initialized():
        raise click.ClickException("已经初始化，不能切换模式；改密或重置请使用对应命令。")
    try:
        secure.ensure_initialized()
    except secure.SecurityError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"初始化完成：{secure.configure()['storage_mode']}。密码未明文保存。")


@cli.command(
    "security-change-password",
    help="Change the shared password with the old one, keeping existing encrypted data.",
)
def security_change_password():
    from weclone.utils import secure_storage as secure

    old_password = click.prompt("输入当前密码", hide_input=True)
    new_password = click.prompt("设置新密码", hide_input=True, confirmation_prompt=True)
    try:
        secure.change_password(old_password, new_password)
    except secure.SecurityError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo("密码已修改，已有数据保留，旧网页会话失效。")


@cli.command("decrypt", help="Export an encrypted file to a new plaintext file with the shared password.")
@click.option(
    "--input", "input_path", required=True, type=click.Path(path_type=Path, exists=True, dir_okay=False)
)
@click.option("--output", "output_path", required=True, type=click.Path(path_type=Path, dir_okay=False))
def decrypt(input_path: Path, output_path: Path):
    from weclone.utils import secure_storage as secure

    try:
        secure.decrypt_file(input_path, output_path)
    except (secure.SecurityError, OSError) as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"已导出明文文件：{output_path}，请妥善保管。")


@cli.command("import-profile", help="Give the AI clone the profile of a build-profile run.")
@click.argument("run", required=False, type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--character", "character_id", help="The clone to give it to, when there are several.")
@click.option("--name", help="The clone's name, when this creates the first one.")
def import_profile(run: Path | None, character_id: str | None, name: str | None):
    import json

    from weclone.data.agent import profile_pipeline as pipeline
    from weclone.harness import characters, knowledge
    from weclone.harness.db import new_id
    from weclone.harness.runtime import Harness

    run = run or pipeline.shown_run() or pipeline.quick_run()
    if run is None:
        raise click.ClickException("还没有构建好的画像，请先运行 weclone-cli build-profile。")
    harness = Harness()
    with harness.store.connect(write=False) as db:
        found = characters.list_characters(db)
    new_name = None
    if character_id is not None:
        if character_id not in {c["id"] for c in found}:
            raise click.ClickException("没有这个分身。")
    elif len(found) == 1:
        character_id = found[0]["id"]
    elif found:
        raise click.ClickException("有多个分身，请用 --character 指定导入给哪一个。")
    else:
        character_id, new_name = new_id(), name or click.prompt("分身的名字，对方会看到这个名字")
    try:
        report = knowledge.import_run(
            harness.store, run, character_id, harness.zone, harness.now_iso(), new_name=new_name
        )
    except knowledge.LibraryError as exc:
        raise click.ClickException(f"导入失败，当前使用的画像没有变：{exc}") from None
    harness.keep_key()
    click.echo(json.dumps(report, ensure_ascii=False, indent=2))
    click.echo("已导入。分身下一次回复起使用这份画像。")


@cli.group(
    "replay",
    help="Test the AI clone on your real chats: build a profile up to a cutoff (build-profile --cutoff), then let "
    "the clone answer the messages after it and compare its answers with yours.",
)
def replay():
    pass


@replay.command("cutoff", help="Suggest a cutoff: the latest day that leaves enough of the chats after it.")
@click.option(
    "--share",
    type=click.FloatRange(0, 1, min_open=True, max_open=True),
    default=0.15,
    show_default=True,
    help="Share of the contacts' messages to leave after the cutoff.",
)
def replay_cutoff(share: float):
    from weclone.data import sources
    from weclone.harness import config
    from weclone.harness.clock import owner_zone
    from weclone.harness.replay import sets

    found = sets.suggest_cutoff(sources.list_sources(), owner_zone(config.load().timezone), share)
    if found is None:
        raise click.ClickException("还没有聊天记录，请先导入聊天来源。")
    day, counts = found
    click.echo(
        f"建议截止日：{day}。之后有 {counts['held_out']}/{counts['contact_utterances']} 段对方的发言，"
        f"{counts['points']} 个回复点，来自 {counts['contacts_with_points']} 个联系人。"
    )
    click.echo(f"下一步：weclone-cli build-profile --purpose clone --cutoff {day}")


@replay.command(
    "build-set",
    help="Build the replay set of a run made with build-profile --cutoff: the chats after the cutoff.",
)
@click.argument("run", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False), help="Where to write the set.")
@click.option(
    "--seed", type=int, default=0, show_default=True, help="Seed of the points drawn for labelling."
)
def replay_build_set(run: Path, output: Path | None, seed: int):
    from weclone.harness import config
    from weclone.harness.clock import owner_zone
    from weclone.harness.replay import runner, sets

    args = config.load()
    try:
        replay_set = sets.build(run, owner_zone(args.timezone), seed)
    except sets.ReplaySetError as exc:
        raise click.ClickException(str(exc)) from None
    output = output or runner.default_dir(args) / "sets" / f"{run.resolve().name}.json"
    output = sets.save(output, replay_set)
    contacts = len({p["contact"] for p in replay_set["points"]})
    click.echo(
        f"回放集：{output}\n{len(replay_set['points'])} 个回复点，来自 {contacts} 个联系人；"
        f"待标注 {len(replay_set['labelled'])} 个，连续集 {len(replay_set['continuous'])} 个。"
    )


@replay.command("run", help="Let the clone answer the points of a replay set. Calls the model service.")
@click.argument("replay_set", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option(
    "--points",
    type=click.Choice(["comparison", "continuous", "labelled", "all"]),
    default="comparison",
    show_default=True,
    help="Which points to answer.",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Seed of the length draws.")
@click.option(
    "--online-memory", is_flag=True, help="Extract memories from the chats as they go, as deployed."
)
@click.option("--limit", type=click.IntRange(min=1), help="Answer only the first this many points.")
@click.option("--output", type=click.Path(path_type=Path, file_okay=False), help="Directory of this run.")
@click.option(
    "--character", "character_id", help="The clone whose name and rules to use, when there are several."
)
@click.option("--name", help="The clone's name, when there is no clone yet.")
def replay_run(
    replay_set: Path,
    points: str,
    seed: int,
    online_memory: bool,
    limit: int | None,
    output: Path | None,
    character_id: str | None,
    name: str | None,
):
    from weclone.harness import config, knowledge
    from weclone.harness.replay import runner, sets

    args = config.load()
    found = runner.deployed_characters(args)
    if character_id is not None:
        found = [c for c in found if c["id"] == character_id]
        if not found:
            raise click.ClickException("没有这个分身。")
    if len(found) > 1:
        raise click.ClickException("有多个分身，请用 --character 指定用哪一个的名字和规则。")
    if found:
        character = found[0]
    elif name:
        character = {"name": name}
    else:
        raise click.ClickException("还没有分身，请用 --name 给回放里的分身起个名字。")
    try:
        replay_run = runner.Replay(
            replay_set,
            points=points,
            seed=seed,
            character=character,
            args=args,
            output=output,
            online_memory=online_memory,
            limit=limit,
        )
        result = replay_run.run()
    except (sets.ReplaySetError, runner.ReplayError, knowledge.LibraryError) as exc:
        raise click.ClickException(str(exc)) from None
    cache = replay_run.replies
    click.echo(
        f"回放完成：{result}（{len(replay_run.records)} 个点，模型请求 {cache.misses} 次，缓存命中 {cache.hits} 次）"
    )


@replay.command("report", help="The scorecard of a replay run that needs no model, written as report.json.")
@click.argument("run_dir", type=click.Path(path_type=Path, exists=True, file_okay=False))
def replay_report(run_dir: Path):
    import json

    from weclone.harness.replay import metrics, sets

    try:
        found = metrics.report(run_dir)
    except sets.ReplaySetError as exc:
        raise click.ClickException(str(exc)) from None
    text = json.dumps(found, ensure_ascii=False, indent=2)
    (run_dir / "report.json").write_text(text + "\n", encoding="utf-8")
    click.echo(text)


@cli.command(
    "server", help="Start the WeClone server: the web UI and the AI clone, optionally with model inference."
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), default=5175, envvar="API_PORT", show_default=True)
@click.option(
    "--run",
    "run_dir",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help="build-profile result directory to serve; defaults to the newest one.",
)
@click.option(
    "--inference", is_flag=True, help="Load the configured model and enable /v1 inference endpoints."
)
@click.option(
    "--demo",
    type=click.Choice(["zh", "en"]),
    is_flag=False,
    flag_value="zh",
    help="Serve the synthetic test profile and chats (Chinese, or English with en) from a temporary workspace removed "
    "on exit, with a copy of the model settings. Password: demo.",
)
@clear_argv
def server(host: str, port: int, run_dir: Path | None, inference: bool, demo: str | None):
    from weclone.server.app import serve

    if demo and run_dir:
        raise click.UsageError("--demo 和 --run 不能同时使用。")
    serve(host=host, port=port, run=run_dir, inference=inference, demo=demo)


@cli.command("dev", help="Start the backend and frontend development server, each reloading on changes.")
@click.option(
    "--demo",
    type=click.Choice(["zh", "en"]),
    is_flag=False,
    flag_value="zh",
    help="Have the backend serve the synthetic test profile and chats, as server --demo does, from one temporary "
    "workspace across its restarts.",
)
@click.pass_context
def dev(ctx: click.Context, demo: str | None):
    import signal
    import subprocess
    import time
    from contextlib import ExitStack

    from weclone.server.app import demo_home

    processes = []
    shutdown_signal = None

    def interrupt(signum, _frame):
        nonlocal shutdown_signal
        shutdown_signal = signum

    def signal_group(process, signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    def stop(process):
        signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        signal_group(process, signal.SIGKILL)
        process.wait()

    # The frontend reloads by itself. The backend starts again when a Python file of the package changes.
    package = Path(__file__).resolve().parent

    def sources() -> dict[Path, int]:
        found = {}
        for path in package.rglob("*.py"):
            try:
                found[path] = path.stat().st_mtime_ns
            except OSError:
                # Gone between listing and reading, as during an editor's save.
                pass
        return found

    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    home = ExitStack()
    try:
        server = [sys.executable, "-m", "weclone.cli", "server", "--port", "5175"]
        env = home.enter_context(demo_home(demo)) if demo else None
        for command in (server, ["pnpm", "--dir", "web", "dev"]):
            if shutdown_signal is not None:
                ctx.exit(128 + shutdown_signal)
            processes.append(
                subprocess.Popen(command, start_new_session=True, env=env if command is server else None)
            )
        click.echo(
            "前端 dev: http://127.0.0.1:5174\n后端: http://127.0.0.1:5175，改了 weclone 的 Python 代码会自动重启\n"
            "按 Ctrl+C 关闭全部服务。"
        )
        seen, checked, ended = sources(), time.monotonic(), False
        while shutdown_signal is None:
            code = processes[1].poll()
            if code is not None:
                ctx.exit(code if code >= 0 else 128 - code)
            # A backend that stopped, as on a syntax error, starts again with the next change.
            if not ended and processes[0].poll() is not None:
                ended = True
                click.echo("后端已退出，改了代码后会自动重启。")
            if time.monotonic() - checked >= 1:
                checked = time.monotonic()
                found = sources()
                if found != seen:
                    seen = found
                    click.echo("后端代码有改动，正在重启后端。")
                    stop(processes[0])
                    processes[0] = subprocess.Popen(server, start_new_session=True, env=env)
                    ended = False
            time.sleep(0.1)
        ctx.exit(128 + shutdown_signal)
    except OSError as exc:
        raise click.ClickException(str(exc)) from None
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            for process in processes:
                signal_group(process, signal.SIGTERM)
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                signal_group(process, signal.SIGKILL)
                process.wait()
        finally:
            home.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


@cli.command(
    "organize-memories",
    help="Induce life domains, classify, and summarize extracted memories.",
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    add_help_option=False,
)
@click.pass_context
def organize_memories(ctx: click.Context):
    """Pass stage options to the memory organization CLI."""
    from weclone.data.agent import organize_memories as organizer

    argv = list(ctx.args)
    config_path = ctx.parent.params.get("config_path") if ctx.parent else None
    if config_path and not any(arg == "--config-path" or arg.startswith("--config-path=") for arg in argv):
        argv.extend(("--config-path", config_path))
    organizer.main(argv)


@cli.command("version", help="Show WeClone version information.")
@with_community_info
def version():
    """Show WeClone version information."""
    pass


def show_community_info():
    console = Console()
    content = Text()
    content.append("📱 Official group\n", style="bold green")
    content.append("   • Telegram: ", style="bold cyan")
    content.append("https://t.me/+JEdak4m0XEQ3NGNl\n", style="bright_blue")
    content.append("   • QQ群: ", style="bold cyan")
    content.append("708067078\n\n", style="bright_green")
    content.append("🌐 Social media\n", style="bold magenta")
    content.append("   • Twitter: ", style="bold cyan")
    content.append("https://x.com/weclone567\n", style="bright_blue")
    content.append("   • 小红书: ", style="bold cyan")
    content.append("🔍 搜索WeClone\n\n", style="bright_blue")
    content.append("📚 Official resources\n", style="bold red")
    content.append("   • Repository: ", style="bold cyan")
    content.append("https://github.com/xming521/WeClone\n", style="bright_blue")
    content.append("   • Homepage: ", style="bold cyan")
    content.append("https://www.weclone.love/\n", style="bright_blue")
    content.append("   • Document: ", style="bold cyan")
    content.append("https://docs.weclone.love/\n\n", style="bright_blue")
    content.append("💡 感谢您的关注和支持！Thank you for your support!", style="bold bright_green")
    panel = Panel(
        content,
        title="🌟 Community & Social Media",
        title_align="center",
        border_style="bright_cyan",
        padding=(1, 2),
    )
    console.print(panel)


def _check_project_root():
    """Check if current directory is project root and verify project name."""
    project_root_marker = "pyproject.toml"
    current_dir = Path(os.getcwd())
    pyproject_path = current_dir / project_root_marker

    if not pyproject_path.is_file():
        logger.error(f"{project_root_marker} file not found in current directory.")
        logger.error("Please ensure you are running this command in the WeClone project root directory.")
        sys.exit(1)

    try:
        with open(pyproject_path, "rb") as f:
            pyproject_data = tomllib.load(f)
        project_name = pyproject_data.get("project", {}).get("name")
        if project_name != "WeClone":
            logger.error("Please ensure you are running in the correct WeClone project root directory.")
            sys.exit(1)
    except tomllib.TOMLDecodeError as e:
        logger.error(f"Error: Unable to parse {pyproject_path} file: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error occurred while reading or processing {pyproject_path}: {e}")
        sys.exit(1)


def _create_settings():
    """A first run has no settings.jsonc yet: copy it from the template in the project root. A settings
    path given with --config-path or WECLONE_CONFIG_PATH is left alone, since a missing file there is more
    likely a wrong path."""
    if "WECLONE_CONFIG_PATH" in os.environ:
        return
    settings, template = Path("settings.jsonc"), Path("settings.template.jsonc")
    if settings.exists() or not template.is_file():
        return
    shutil.copyfile(template, settings)
    logger.info(f"Created {settings} from {template}")


def _check_versions():
    """Compare local settings.jsonc version with config file guide version in pyproject.toml"""
    from weclone.utils import secure_storage as secure

    if tomllib is None:  # Skip check if toml parser failed to import
        return

    ROOT_DIR = Path(__file__).parent.parent
    SETTINGS_PATH = Path(os.environ.get("WECLONE_CONFIG_PATH") or secure.HOME / "settings.jsonc")
    PYPROJECT_PATH = ROOT_DIR / "pyproject.toml"

    settings_version = None
    config_guide_version = None
    project_version = None

    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                content = f.read()
                settings_data = pyjson5.loads(content)
                settings_version = settings_data.get("version")
        except Exception as e:
            logger.error(f"Error: Unable to read or parse {SETTINGS_PATH}: {e}")
            logger.error("Please ensure settings.jsonc file exists and is properly formatted.")
            sys.exit(1)
    else:
        logger.error(f"Error: Config file {SETTINGS_PATH} not found.")
        logger.error("Please ensure settings.jsonc file is located in the project root directory.")
        sys.exit(1)

    if PYPROJECT_PATH.exists():
        try:
            with open(PYPROJECT_PATH, "rb") as f:  # tomllib requires binary mode
                pyproject_data = tomllib.load(f)
                weclone_tool_data = pyproject_data.get("tool", {}).get("weclone", {})
                config_guide_version = weclone_tool_data.get("config_version")
                project_version = pyproject_data.get("project", {}).get("version")
        except Exception as e:
            logger.warning(
                f"Warning: Unable to read or parse {PYPROJECT_PATH}: {e}. Cannot check if config file is up to date."
            )
    else:
        logger.warning(
            f"Warning: File {PYPROJECT_PATH} not found. Cannot check if config file is up to date."
        )

    if not settings_version:
        logger.error(f"Error: 'version' field not found in {SETTINGS_PATH}.")
        logger.error("Please copy from settings.template.jsonc or update your settings.jsonc file.")
        sys.exit(1)

    if config_guide_version:
        if settings_version != config_guide_version:
            logger.warning(
                f"Warning: Your settings.jsonc file version ({settings_version}) does not match the project's recommended config version ({config_guide_version})."
            )
            logger.warning(
                "This may cause unexpected behavior or errors. Please copy from settings.template.jsonc or update your settings.jsonc file."
            )

        logger.info(f"📦 Project Version: {project_version}")
        logger.info(f"⚙️  Config Version: {settings_version}")
    elif PYPROJECT_PATH.exists():  # If file exists but version not found
        logger.warning(
            f"Warning: 'config_version' field not found under [tool.weclone] in {PYPROJECT_PATH}. "
            "Cannot confirm if your settings.jsonc is the latest config version."
        )


if __name__ == "__main__":
    cli()
