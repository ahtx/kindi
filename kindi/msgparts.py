"""OpenAI message content as text for the chat templates that take a string (#147).

Clients may send a message's content as a list of parts ([{"type": "text", "text": ...}], OpenHands, pi) on any role:
system, user, assistant and tool. A template that adds, trims or tests the content as a string fails on a list
("must be str, not list") or renders the list's Python form into the prompt. text_of() is the text of the text parts;
text_messages() is a copy of the messages with each such content as text.

Image parts carry no text here. The server refuses them with a 400 for a model without image input before any template
(server.generate, kindi/vision/parts.py); with KINDI_IMAGES=ignore they are dropped. Templates that read the parts
themselves (Gemma 4, the Qwen3.5 image path in chat.content_of) do not use this module.
"""

TEXT_TYPES = ("text", "input_text", "output_text")


def text_of(content):
    """content as text: None is empty, a string is itself, a list of parts is the text of its text parts in order"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, (list, tuple)):
        out = []
        for p in content:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and p.get("type", "text") in TEXT_TYPES and isinstance(p.get("text"), str):
                out.append(p["text"])
        return "".join(out)
    return str(content)


def text_messages(messages):
    """the messages with list content as text. Other messages are not copied: string content, and None, which each
    template treats in its own way (an assistant message with only tool calls) as before"""
    out = []
    for m in messages or ():
        if isinstance(m, dict) and isinstance(m.get("content"), (list, tuple, dict)):
            m = dict(m, content=text_of(m["content"]))
        out.append(m)
    return out
