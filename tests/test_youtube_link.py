import pytest

from seohyeon_analyzer.youtube_link import (
  YoutubeLinkError,
  parse_youtube_id,
  watch_url,
)

ID = "c24OipW5j-M"


@pytest.mark.parametrize(
  "text",
  [
    ID,
    f"  {ID}\n",
    f"https://www.youtube.com/watch?v={ID}",
    f"http://youtube.com/watch?v={ID}",
    f"https://m.youtube.com/watch?v={ID}&t=120s",
    f"https://www.youtube.com/watch?list=PLabc&v={ID}",
    f"https://youtu.be/{ID}",
    f"https://youtu.be/{ID}?si=abcdef&t=30",
    f"youtu.be/{ID}",
    f"www.youtube.com/watch?v={ID}",
    f"https://www.youtube.com/live/{ID}?feature=share",
    f"https://www.youtube.com/shorts/{ID}",
    f"https://www.youtube.com/embed/{ID}",
    f"https://www.youtube-nocookie.com/embed/{ID}",
    f"HTTPS://WWW.YOUTUBE.COM/watch?v={ID}",
  ],
)
def test_parses_video_id(text):
  assert parse_youtube_id(text) == ID


@pytest.mark.parametrize(
  "text",
  [
    "",
    "   ",
    None,
    123,
    "c24OipW5j-",  # 10자
    "c24OipW5j-MM",  # 12자
    "https://www.youtube.com/watch",
    "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/",
    "https://www.youtube.com/channel/UCabcdefghij",
    "https://www.youtube.com/playlist?list=PLabcdefghi",
    "https://youtu.be/",
    f"https://example.com/watch?v={ID}",
    f"https://notyoutube.com/watch?v={ID}",
    f"https://youtube.com.example.com/watch?v={ID}",
    "https://[bad/watch?v=x",
  ],
)
def test_rejects_non_video_links(text):
  with pytest.raises(YoutubeLinkError):
    parse_youtube_id(text)


def test_watch_url():
  base = f"https://www.youtube.com/watch?v={ID}"
  assert watch_url(ID) == base
  assert watch_url(ID, 0) == base + "&t=0s"
  # 초 아래는 버린다.
  assert watch_url(ID, 75.9) == base + "&t=75s"


def test_watch_url_rejects_bad_input():
  with pytest.raises(YoutubeLinkError):
    watch_url("짧다")
  with pytest.raises(ValueError):
    watch_url(ID, -1)
