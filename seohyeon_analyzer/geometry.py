"""화면 영역(사각형) 표현."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
  """픽셀 단위 사각형. (x, y)는 왼쪽 위 모서리다."""

  x: int
  y: int
  w: int
  h: int

  def __post_init__(self):
    for name in ("x", "y", "w", "h"):
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Rect.{name}은 정수여야 한다: {value!r}")
    if self.x < 0 or self.y < 0:
      raise ValueError(f"Rect 위치는 0 이상이어야 한다: {self}")
    if self.w <= 0 or self.h <= 0:
      raise ValueError(f"Rect 크기는 1 이상이어야 한다: {self}")

  @property
  def right(self):
    return self.x + self.w

  @property
  def bottom(self):
    return self.y + self.h

  def fits_in(self, width, height):
    """이 사각형이 (width, height) 크기 화면 안에 들어가는가."""
    return self.right <= width and self.bottom <= height

  def crop(self, image):
    """image에서 이 영역을 잘라낸 뷰를 돌려준다."""
    return image[self.y:self.bottom, self.x:self.right]
