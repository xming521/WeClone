"""Replay: the clone answers at moments of the owner's real chats, and its answers are scored against what the owner
really said then (WC-exp/docs/Harness.md「回放 评估」).

    sets     the replay set: the chats after a cutoff, the points to answer, the sets they are drawn into
    store    the business database of a run, in memory, with each answer undone
    runner   a run: the deployed code on a simulated clock, the owner's real words in the history
    metrics  the scorecard's items that need no model

The labels of the points and the judge, which call a model, are in WC-exp/eval/harness_replay.
"""
