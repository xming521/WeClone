"""How the prompts, and the texts models write under them, name the two sides of a chat: the owner as <我>, the
contact as <对方>.

One stored memory or fact is read in several voices: the owner's pages say 我, the clone's prompt 你, an assistant
用户. So extraction writes marks no ordinary text contains, and each reader puts its own word in their place. Away from
its chat, a memory names the contact by id instead, as P1 (organize_memories.prompt_record).
"""

import re

OWNER = "<我>"
CONTACT = "<对方>"

# 我 where the owner means themselves: not in quoted words, whose 我 is whoever said them, nor as the end of a word such
# as 自我. A miss here still reads as 我 on the owner's pages.
FIRST_PERSON = re.compile(r"“[^”]*”|「[^」]*」|\"[^\"]*\"|(?<![自忘唯])我")


def as_first_person(text: str) -> str:
    """A text as the owner reads it."""
    return text.replace(OWNER, "我").replace(CONTACT, "对方")


def from_first_person(text: str) -> str:
    """What the owner typed, as it is stored."""
    return FIRST_PERSON.sub(lambda m: OWNER if m.group() == "我" else m.group(), as_first_person(text))


def naming_rule(contact: str) -> str:
    """The rule a prompt gives for naming people; `contact` is how its answers name the chat's contact."""
    return (
        f"称呼写法：输出里，本人始终写“{OWNER}”，聊天对象始终写{contact}。其他人写姓名、称呼或关系，"
        "例如“室友”“一位招聘老师”，不用“对方”“他”“她”这类代词指代。\n"
    )
