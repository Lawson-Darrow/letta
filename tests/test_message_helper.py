import pytest

from letta.errors import LettaInvalidArgumentError
from letta.helpers.message_helper import (
    convert_message_creates_to_messages,
    resolve_tool_return_images,
    translate_openai_message_content,
)
from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import Base64Image, ImageContent, TextContent, UrlImage
from letta.schemas.message import MessageCreate


@pytest.mark.asyncio
async def test_convert_message_creates_to_messages_rejects_file_image_urls():
    message = MessageCreate(
        role="user",
        content=[
            TextContent(text="describe this image"),
            ImageContent(source=UrlImage(url="file:///etc/hostname")),
        ],
    )

    with pytest.raises(LettaInvalidArgumentError, match="Unsupported image URL scheme 'file'"):
        await convert_message_creates_to_messages(
            [message],
            agent_id="agent-test",
            timezone="UTC",
            run_id="run-test",
            wrap_user_message=False,
            wrap_system_message=False,
        )


@pytest.mark.asyncio
async def test_resolve_tool_return_images_rejects_file_image_urls():
    with pytest.raises(LettaInvalidArgumentError, match="Unsupported image URL scheme 'file'"):
        await resolve_tool_return_images([ImageContent(source=UrlImage(url="file:///etc/passwd"))])


@pytest.mark.asyncio
async def test_convert_message_creates_to_messages_keeps_data_urls_supported():
    message = MessageCreate(
        role="user",
        content=[ImageContent(source=UrlImage(url="data:image/png;base64,dGVzdA=="))],
    )

    converted_messages = await convert_message_creates_to_messages(
        [message],
        agent_id="agent-test",
        timezone="UTC",
        run_id="run-test",
        wrap_user_message=False,
        wrap_system_message=False,
    )

    image_source = converted_messages[0].content[0].source
    assert isinstance(image_source, Base64Image)
    assert image_source.media_type == "image/png"
    assert image_source.data == "dGVzdA=="


def test_translate_openai_message_content_passes_through_string():
    assert translate_openai_message_content("hello") == "hello"


def test_translate_openai_message_content_normalizes_data_image_url():
    # Regression for letta-ai/letta#3346: the OpenAI-compat endpoint must accept the
    # standard OpenAI image_url content block (base64 data URL) and translate it into
    # Letta's native ImageContent before MessageCreate validation.
    content = [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,dGVzdA=="}},
    ]

    translated = translate_openai_message_content(content)

    assert isinstance(translated[0], TextContent)
    assert translated[0].text == "What is in this image?"
    assert isinstance(translated[1], ImageContent)
    assert isinstance(translated[1].source, Base64Image)
    assert translated[1].source.media_type == "image/png"
    assert translated[1].source.data == "dGVzdA=="

    # The translated content must now validate against MessageCreate (previously raised 422).
    message = MessageCreate(role=MessageRole.user, content=translated)
    assert isinstance(message.content[1], ImageContent)


def test_translate_openai_message_content_normalizes_remote_image_url():
    content = [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]

    translated = translate_openai_message_content(content)

    assert isinstance(translated[0], ImageContent)
    assert isinstance(translated[0].source, UrlImage)
    assert translated[0].source.url == "https://example.com/cat.png"


def test_translate_openai_message_content_rejects_missing_url():
    with pytest.raises(LettaInvalidArgumentError, match="missing a string 'image_url.url'"):
        translate_openai_message_content([{"type": "image_url", "image_url": {}}])
