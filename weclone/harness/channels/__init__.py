"""Channels: the chat platform accounts a clone is reached on. An adapter on the platform's side (an AstrBot plugin,
say) connects one WebSocket to the harness per channel and only carries messages: what the contacts send comes up as
events, what the clone says goes down when it is due. Waiting, merging and cancelling happen in the harness alone.
"""
