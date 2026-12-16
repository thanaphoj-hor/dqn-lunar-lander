"""The same 16:9 instrument panel is used in the window and preview clips."""

import math
from functools import lru_cache

import pygame

SIZE = (1280, 720)
DARK = "#0b1321"
PANEL = "#142237"
WHITE = "#f3f7ff"
MUTED = "#a2b6cd"
MINT = "#65e5bc"
BLUE = "#69beff"
AMBER = "#ffb66e"
BUTTONS = ("Pause", "Next", "1x", "2x", "4x", "Best", "Latest")


@lru_cache
def font(size):
    return pygame.font.Font(None, size)


def text(canvas, value, x, y, size=26, color=WHITE):
    canvas.blit(font(size).render(str(value), True, color), (x, y))


def button(index):
    return pygame.Rect(20 + index * 129, 660, 117, 43)


def controls(canvas, paused, speed, selected):
    canvas.fill(DARK, (0, 650, 1280, 70))
    for i, label in enumerate(BUTTONS):
        active = label.lower() in (selected, f"{speed}x")
        rect = button(i)
        pygame.draw.rect(canvas, MINT if active else PANEL, rect, border_radius=9)
        title = "Resume" if paused and not i else label
        words = font(25).render(title, True, DARK if active else WHITE)
        canvas.blit(words, words.get_rect(center=rect.center))
    text(canvas, "SPACE    Pause     N    Next     ESC    Quit", 948, 674, 21, MUTED)


def status(flight):
    result = flight.result
    if result is None:
        return "IN FLIGHT", BLUE
    if result.target_success:
        return "TARGET SUCCESS", MINT
    if result.safe_landing:
        return "SAFE  /  MISSED TARGET", AMBER
    if result.crash:
        return "CRASH", AMBER
    return result.reason.upper(), AMBER


def draw(canvas, flight, name):
    canvas.fill(DARK)
    text(canvas, "LUNAR LANDER", 20, 14, 27, MINT)
    text(canvas, flight.run.run_id[:52], 216, 15, 24, MUTED)
    text(canvas, f"{name.upper()}    /    EP {flight.episode:,}", 945, 14, 27)
    frame = pygame.surfarray.make_surface(flight.env.render().swapaxes(0, 1))
    canvas.blit(pygame.transform.smoothscale(frame, (900, 600)), (20, 45))
    pygame.draw.rect(canvas, PANEL, (940, 45, 320, 600), border_radius=14)
    ctx = flight.context
    x, y, _, _, angle = flight.obs[:5]
    text(canvas, "ASSIGNED ZONE", 962, 70, 22, MUTED)
    text(canvas, ctx.target_side.value.upper(), 962, 99, 49, BLUE)
    low, high = ctx.zone_bounds
    text(canvas, f"X   {low:+.2f}  to  {high:+.2f}", 962, 151, 25)
    values = (
        ("Position X", f"{x:+.4f}"),
        ("Height Y", f"{y:+.3f}"),
        ("Tilt", f"{math.degrees(angle):+.1f} deg"),
        ("Reward", f"{flight.reward:+.1f}"),
        ("Step", flight.steps),
    )
    for i, (key, value) in enumerate(values):
        text(canvas, key, 962, 205 + 37 * i, 25, MUTED)
        text(canvas, value, 1110, 205 + 37 * i, 26)
    label, color = status(flight)
    text(canvas, label, 962, 409, 24, color)
    text(canvas, "PREVIEW  /  THIS CHECKPOINT", 962, 477, 20, MUTED)
    score = flight.score
    for i, (key, n) in enumerate((("Safe", score.safe), ("Target", score.successes))):
        rate = (
            f"{n}/{score.completed}   {n / score.completed:.0%}"
            if score.completed
            else "—"
        )
        text(canvas, key, 962, 513 + i * 36, 25)
        text(canvas, rate, 1060, 513 + i * 36, 25, MINT)
    text(canvas, f"Reset seed   {ctx.reset_seed}", 962, 605, 22, MUTED)
