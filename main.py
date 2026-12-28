import asyncio
import base64
import io
import json
import math
import os
import random
import re
import struct
import tempfile
import threading
import time
import urllib.parse
import wave

import pygame
import requests

try:
    import edge_tts
    HAS_TTS = True
except ImportError:
    HAS_TTS = False

try:
    import sounddevice as sd
    import numpy as np
    HAS_PC_MIC = True
except ImportError:
    HAS_PC_MIC = False

try:
    from jnius import autoclass
    from android.permissions import request_permissions, Permission
    HAS_ANDROID = True
except ImportError:
    HAS_ANDROID = False

DEFAULT_GROQ_KEY = ""
DEFAULT_POLLINATIONS_KEY = ""

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_AUDIO_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={key}"
POLLINATIONS_GEN_URL = "https://gen.pollinations.ai/image/{prompt}?width={w}&height={h}&model=flux&seed={seed}"

GROQ_CHAT_MODEL = "openai/gpt-oss-120b"
STT_MODEL = "whisper-large-v3-turbo"

COMM_MODES = [
    {"id": "full_text", "short": "Full Metin"},
    {"id": "stt_only", "short": "Ses->Metin"},
    {"id": "tts_only", "short": "Metin->Ses"},
    {"id": "full_voice", "short": "Full Ses"},
]

VOICES = [
    {"id": "tr-TR-EmelNeural", "label": "Emel (Kadın - Sıcak)", "rate": "+0%", "pitch": "+0Hz"},
    {"id": "tr-TR-EmelNeural", "label": "Selin (Kadın - Genç)", "rate": "+8%", "pitch": "+6Hz"},
    {"id": "tr-TR-AhmetNeural", "label": "Ahmet (Erkek - Tok)", "rate": "-2%", "pitch": "-2Hz"},
    {"id": "tr-TR-AhmetNeural", "label": "Kerem (Erkek - Dinamik)", "rate": "+7%", "pitch": "+5Hz"},
]

PERSONAS = [
    {"id": "assistant", "label": "Asistan", "prompt": "Sen Maho adında zeki, pratik ve net cevaplar veren kişisel bir yapay zeka asistanısın."},
    {"id": "coder", "label": "Kod Ustası", "prompt": "Sen Maho adında uzman bir yazılım ve oyun geliştiricisisin. Temiz, hatasız ve açıklamalı kod yazarsın."},
    {"id": "science", "label": "Bilim Hocası", "prompt": "Sen Maho adında fizik, matematik ve mühendislik konularını somut örneklerle anlatan bir bilim rehberisin."},
    {"id": "buddy", "label": "Kanka Modu", "prompt": "Sen Maho adında samimi, enerjik ve doğal konuşan bir yol arkadaşısın; kısa ve akıcı cümleler kurarsın."},
]

TEMP_PRESETS = [
    {"label": "Kesin", "val": 0.2},
    {"label": "Dengeli", "val": 0.7},
    {"label": "Yaratıcı", "val": 1.1},
]

REACTIONS_25 = [
    {"id": "neutral", "label": "Sakin", "color": (255, 165, 35)},
    {"id": "happy", "label": "Mutlu", "color": (255, 185, 45)},
    {"id": "excited", "label": "Heyecanlı", "color": (255, 205, 55)},
    {"id": "laughing", "label": "Kahkaha", "color": (110, 235, 150)},
    {"id": "love", "label": "Sevgi Dolu", "color": (255, 95, 165)},
    {"id": "proud", "label": "Gururlu", "color": (130, 175, 255)},
    {"id": "wink", "label": "Göz Kırpma", "color": (255, 175, 40)},
    {"id": "curious", "label": "Meraklı", "color": (175, 145, 255)},
    {"id": "listening", "label": "Seni Dinliyor", "color": (75, 215, 255)},
    {"id": "thinking", "label": "Düşünüyor", "color": (55, 230, 120)},
    {"id": "deep_focus", "label": "Derin Analiz", "color": (40, 200, 105)},
    {"id": "speaking", "label": "Konuşuyor", "color": (65, 165, 255)},
    {"id": "explaining", "label": "Anlatıyor", "color": (90, 185, 255)},
    {"id": "angry", "label": "Kızgın", "color": (250, 65, 65)},
    {"id": "furious", "label": "Çok Sinirli", "color": (230, 30, 40)},
    {"id": "annoyed", "label": "Bozulmuş", "color": (255, 115, 50)},
    {"id": "sad", "label": "Üzgün", "color": (95, 150, 230)},
    {"id": "crying", "label": "Ağlıyor", "color": (80, 160, 245)},
    {"id": "token_limit", "label": "Token Doldu!", "color": (255, 210, 25)},
    {"id": "error_dead", "label": "Sistem Hatası!", "color": (245, 40, 50)},
    {"id": "shocked", "label": "Şaşkın", "color": (255, 215, 85)},
    {"id": "bored", "label": "Sıkıldı...", "color": (165, 155, 195)},
    {"id": "sleepy", "label": "Uykulu", "color": (135, 130, 215)},
    {"id": "smug", "label": "Bilmiş", "color": (185, 120, 255)},
    {"id": "cool", "label": "Havalı", "color": (70, 210, 240)},
]

REACTION_MAP = {r["id"]: r for r in REACTIONS_25}

THEMES = {
    "dark": {
        "bg": (11, 14, 20),
        "panel": (19, 24, 34),
        "panel_alt": (27, 34, 48),
        "border": (44, 54, 74),
        "text": (235, 240, 248),
        "muted": (136, 149, 173),
        "accent": (92, 156, 255),
        "accent2": (168, 118, 255),
        "highlight": (245, 158, 11),
        "user_bubble": (33, 62, 108),
        "ai_bubble": (24, 30, 42),
        "kb_bg": (16, 20, 28),
        "key_bg": (34, 41, 56),
        "key_press": (66, 82, 112),
    },
    "light": {
        "bg": (242, 245, 250),
        "panel": (255, 255, 255),
        "panel_alt": (232, 237, 246),
        "border": (205, 214, 228),
        "text": (22, 28, 38),
        "muted": (102, 114, 134),
        "accent": (37, 99, 235),
        "accent2": (124, 58, 237),
        "highlight": (217, 119, 6),
        "user_bubble": (219, 234, 254),
        "ai_bubble": (255, 255, 255),
        "kb_bg": (224, 230, 240),
        "key_bg": (255, 255, 255),
        "key_press": (196, 210, 232),
    },
}

EMOJI_PATTERN = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF\U00002600-\U000027BF\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF\U00002B00-\U00002BFF\U0000FE0F]+",
    flags=re.UNICODE,
)


def strip_emojis(text: str) -> str:
    return re.sub(r" {2,}", " ", EMOJI_PATTERN.sub("", text)).strip()


def get_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("segoeui", "roboto", "droidsans", "arial", "dejavusans", "liberationsans"):
        p = pygame.font.match_font(name, bold=bold)
        if p:
            return pygame.font.Font(p, size)
    return pygame.font.SysFont(None, size, bold=bold)


class FastTextCache:
    def __init__(self, limit: int = 320):
        self.cache: dict[tuple, pygame.Surface] = {}
        self.limit = limit

    def render(self, font: pygame.font.Font, text: str, color: tuple) -> pygame.Surface:
        key = (id(font), text, color)
        surf = self.cache.get(key)
        if surf is None:
            if len(self.cache) >= self.limit:
                self.cache.pop(next(iter(self.cache)))
            surf = font.render(text, True, color)
            self.cache[key] = surf
        return surf


TEXT_CACHE = FastTextCache()


def wrap_text(text: str, font: pygame.font.Font, max_w: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        if not para:
            out.append("")
            continue
        cur = ""
        for word in para.split(" "):
            cand = f"{cur} {word}".strip()
            if font.size(cand)[0] <= max_w:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                while font.size(word)[0] > max_w and len(word) > 1:
                    cut = len(word) - 1
                    while cut > 1 and font.size(word[:cut])[0] > max_w:
                        cut -= 1
                    out.append(word[:cut])
                    word = word[cut:]
                cur = word
        if cur:
            out.append(cur)
    return out


def _quad_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], steps: int = 14) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0], mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]))
    return pts


def _draw_glow_curve(surf: pygame.Surface, color: tuple, pts: list[tuple[float, float]], width: int):
    if len(pts) < 2:
        return
    glow_col = (min(255, color[0] // 2 + 40), min(255, color[1] // 2 + 40), min(255, color[2] // 2 + 40), 110)
    core_col = (min(255, color[0] + 85), min(255, color[1] + 85), min(255, color[2] + 85), 255)
    int_pts = [(int(x), int(y)) for x, y in pts]
    pygame.draw.lines(surf, glow_col, False, int_pts, width + 6)
    pygame.draw.lines(surf, (*color, 255), False, int_pts, width)
    pygame.draw.lines(surf, core_col, False, int_pts, max(2, width // 2))
    r_outer = (width + 6) // 2
    r_mid = width // 2
    for x, y in (int_pts[0], int_pts[-1]):
        pygame.draw.circle(surf, glow_col, (x, y), r_outer)
        pygame.draw.circle(surf, (*color, 255), (x, y), r_mid)


class LoonaOledFace:
    def __init__(self):
        self.mood = "neutral"
        self.t = 0.0
        self.blink_timer = 2.6
        self.blink_amt = 0.0
        self.mouth_open = 0.0
        self.cur_color = [255.0, 165.0, 35.0]
        self.look_x = 0.0
        self.look_y = 0.0
        self.head_tilt = 0.0
        self.particles: list[dict] = []
        self._grad_cache: dict[tuple, pygame.Surface] = {}

    def set_mood(self, mood_id: str):
        if mood_id in REACTION_MAP:
            self.mood = mood_id

    def _get_luminous_eye_texture(self, w: int, h: int, c_rgb: tuple) -> pygame.Surface:
        quant = (w, h, (c_rgb[0] // 12) * 12, (c_rgb[1] // 12) * 12, (c_rgb[2] // 12) * 12)
        cached = self._grad_cache.get(quant)
        if cached is not None:
            return cached
        if len(self._grad_cache) > 48:
            self._grad_cache.pop(next(iter(self._grad_cache)))

        tex = pygame.Surface((w, h), pygame.SRCALPHA)
        layers = 10
        for i in range(layers):
            p = i / (layers - 1)
            edge_r = max(0, int(c_rgb[0] * 0.78))
            edge_g = max(0, int(c_rgb[1] * 0.65))
            edge_b = max(0, int(c_rgb[2] * 0.55))
            hot_r = min(255, int(c_rgb[0] * 0.35 + 215))
            hot_g = min(255, int(c_rgb[1] * 0.35 + 210))
            hot_b = min(255, int(c_rgb[2] * 0.35 + 195))
            ease = p * p
            r = int(edge_r + (hot_r - edge_r) * ease)
            g = int(edge_g + (hot_g - edge_g) * ease)
            b = int(edge_b + (hot_b - edge_b) * ease)
            inset_x = int((w * 0.34) * p)
            inset_y = int((h * 0.34) * p)
            rect = pygame.Rect(inset_x, int(inset_y * 1.15), max(4, w - inset_x * 2), max(4, h - inset_y * 2))
            rad = max(4, int(min(rect.width, rect.height) * 0.34))
            pygame.draw.rect(tex, (r, g, b, 255), rect, border_radius=rad)

        self._grad_cache[quant] = tex
        return tex

    def update(self, dt: float, mic_level: float = 0.0, is_speaking: bool = False):
        self.t += dt
        info = REACTION_MAP.get(self.mood, REACTIONS_25[0])
        target_col = info["color"]
        blend = min(1.0, dt * 8.0)
        for i in range(3):
            self.cur_color[i] += (target_col[i] - self.cur_color[i]) * blend

        if self.mood in ("error_dead", "laughing", "sleepy", "wink"):
            self.blink_amt = 0.0
        else:
            self.blink_timer -= dt
            if self.blink_timer <= 0.0:
                self.blink_amt += dt * 12.0
                if self.blink_amt >= 2.0:
                    self.blink_amt = 0.0
                    self.blink_timer = random.uniform(2.2, 4.6)

        tx, ty, ttilt = 0.0, 0.0, 0.0
        if self.mood == "curious":
            tx = math.sin(self.t * 1.8) * 10.0
            ttilt = 7.0
        elif self.mood == "bored":
            tx = math.sin(self.t * 0.9) * 11.0
            ty = -7.0 + math.cos(self.t * 0.9) * 3.0
            ttilt = -5.0
        elif self.mood in ("thinking", "deep_focus"):
            tx = math.sin(self.t * 2.1) * 9.0
            ty = -8.0
        elif self.mood == "annoyed":
            tx = 11.0
            ty = -3.0
        elif self.mood == "error_dead":
            ttilt = -12.0
        elif self.mood in ("angry", "furious"):
            ttilt = math.sin(self.t * 30.0) * (2.2 if self.mood == "furious" else 0.5)

        self.look_x += (tx - self.look_x) * blend
        self.look_y += (ty - self.look_y) * blend
        self.head_tilt += (ttilt - self.head_tilt) * blend

        if is_speaking or self.mood in ("speaking", "explaining"):
            syl = abs(math.sin(self.t * 14.0)) * 0.65 + abs(math.sin(self.t * 7.5)) * 0.35
            t_open = 0.2 + syl * 0.8
        elif self.mood == "listening":
            t_open = min(0.7, mic_level * 2.8)
        elif self.mood in ("laughing", "excited", "shocked"):
            t_open = 0.75
        else:
            t_open = 0.0
        self.mouth_open += (t_open - self.mouth_open) * min(1.0, dt * 18.0)

        if random.random() < dt * 6.0 and len(self.particles) < 12:
            if self.mood in ("token_limit", "crying"):
                side = random.choice((-1, 1))
                self.particles.append({"kind": "tear", "x": side * 54, "y": 16, "vx": side * 4, "vy": 62, "life": 0.95})
            elif self.mood == "love":
                self.particles.append({"kind": "heart", "x": random.uniform(-75, 75), "y": 15, "vx": 0, "vy": -42, "life": 1.0})
            elif self.mood in ("sleepy", "bored") and random.random() < 0.45:
                self.particles.append({"kind": "zzz", "x": 64, "y": -48, "vx": 14, "vy": -28, "life": 1.2})

        alive = []
        for p in self.particles:
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["life"] -= dt
            if p["life"] > 0:
                alive.append(p)
        self.particles = alive

    def render_surface(self, target_size: int, mic_level: float = 0.0) -> pygame.Surface:
        ss = int(target_size * 1.5)
        surf = pygame.Surface((ss, ss), pygame.SRCALPHA)
        cx, cy = ss // 2, ss // 2
        c_rgb = (int(self.cur_color[0]), int(self.cur_color[1]), int(self.cur_color[2]))

        pulse = 1.0 + 0.04 * math.sin(self.t * 4.0) + min(0.18, mic_level * 0.6)
        for idx, alpha in ((3, 18), (2, 32), (1, 55)):
            rad = int((ss * 0.34 + idx * 14) * pulse)
            pygame.draw.circle(surf, (*c_rgb, alpha), (cx, cy), rad)

        visor_w = int(ss * 0.78)
        visor_h = int(ss * 0.66)
        visor_rect = pygame.Rect(cx - visor_w // 2, cy - visor_h // 2, visor_w, visor_h)
        pygame.draw.rect(surf, (*c_rgb, 210), visor_rect.inflate(10, 10), border_radius=int(visor_h * 0.42))
        pygame.draw.rect(surf, (38, 43, 54), visor_rect.inflate(4, 4), border_radius=int(visor_h * 0.40))
        pygame.draw.rect(surf, (10, 11, 14), visor_rect, border_radius=int(visor_h * 0.38))

        glass_rect = pygame.Rect(visor_rect.x + 24, visor_rect.y + 8, visor_rect.width - 48, 16)
        pygame.draw.ellipse(surf, (255, 255, 255, 22), glass_rect)

        if self.mood in ("thinking", "deep_focus"):
            for k in range(3):
                ang = self.t * 3.6 + k * (2 * math.pi / 3)
                ox = cx + int(math.cos(ang) * (visor_w * 0.36))
                oy = cy + int(math.sin(ang) * (visor_h * 0.32))
                pygame.draw.circle(surf, (70, 255, 145, 200), (ox, oy), 7)

        eye_sep = int(visor_w * 0.23)
        eye_y = cy - int(visor_h * 0.06) + int(self.look_y)
        for side in (-1, 1):
            ex = cx + side * eye_sep + int(self.look_x)
            self._draw_loona_eye(surf, ex, eye_y, side, visor_w, visor_h, c_rgb)

        self._draw_oled_mouth(surf, cx, cy + int(visor_h * 0.25), visor_w, c_rgb)

        for p in self.particles:
            px = int(cx + p["x"] * (ss / 260.0))
            py = int(cy + p["y"] * (ss / 260.0))
            al = max(0, min(255, int(p["life"] * 240)))
            if p["kind"] == "tear":
                pygame.draw.ellipse(surf, (100, 210, 255, al), (px - 5, py - 9, 10, 18))
            elif p["kind"] == "heart":
                pygame.draw.circle(surf, (255, 105, 175, al), (px - 4, py), 5)
                pygame.draw.circle(surf, (255, 105, 175, al), (px + 4, py), 5)
                pygame.draw.polygon(surf, (255, 105, 175, al), [(px - 9, py + 1), (px + 9, py + 1), (px, py + 11)])
            elif p["kind"] == "zzz":
                z_surf = TEXT_CACHE.render(get_font(16, True), "z", (185, 185, 255))
                surf.blit(z_surf, (px, py))

        if abs(self.head_tilt) > 0.3:
            surf = pygame.transform.rotozoom(surf, self.head_tilt, 1.0)
        return pygame.transform.smoothscale(surf, (target_size, target_size))

    def _draw_loona_eye(self, surf: pygame.Surface, ex: int, ey: int, side: int, vw: int, vh: int, c_rgb: tuple):
        ew = int(vw * 0.29)
        eh = int(vh * 0.38)

        if self.mood == "error_dead":
            r = int(ew * 0.44)
            _draw_glow_curve(surf, c_rgb, [(ex - r, ey - r), (ex + r, ey + r)], 9)
            _draw_glow_curve(surf, c_rgb, [(ex + r, ey - r), (ex - r, ey + r)], 9)
            return

        is_wink_eye = (self.mood == "wink" and side == -1)
        is_blink = (0.6 < self.blink_amt < 1.4)
        if self.mood in ("laughing", "happy") or is_wink_eye or is_blink:
            arc_w = int(ew * 1.08)
            arc_h = int(eh * 0.42)
            arch_surf = pygame.Surface((arc_w + 16, arc_h + 24), pygame.SRCALPHA)
            ax, ay = (arc_w + 16) // 2, arc_h + 8
            top_c = _quad_bezier((8, ay), (ax, 2), (arc_w + 8, ay), 14)
            bot_c = _quad_bezier((arc_w + 8, ay), (ax, int(ay * 0.58)), (8, ay), 14)
            poly = [(int(x), int(y)) for x, y in (top_c + bot_c)]
            pygame.draw.polygon(arch_surf, (*c_rgb, 255), poly)
            inner_col = (min(255, c_rgb[0] + 75), min(255, c_rgb[1] + 75), min(255, c_rgb[2] + 75), 255)
            inner_top = _quad_bezier((14, ay - 2), (ax, 7), (arc_w + 2, ay - 2), 12)
            inner_bot = _quad_bezier((arc_w + 2, ay - 2), (ax, int(ay * 0.52)), (14, ay - 2), 12)
            pygame.draw.polygon(arch_surf, inner_col, [(int(x), int(y)) for x, y in (inner_top + inner_bot)])
            if abs(self.head_tilt) < 0.5:
                arch_surf = pygame.transform.rotate(arch_surf, -side * 6)
            surf.blit(arch_surf, arch_surf.get_rect(center=(ex, ey + 6)))
            return

        if self.mood == "shocked":
            ew = int(ew * 1.12)
            eh = int(eh * 1.12)
        elif self.mood == "sleepy":
            eh = int(eh * 0.34)

        eye_surf = pygame.Surface((ew + 12, eh + 12), pygame.SRCALPHA)
        grad_tex = self._get_luminous_eye_texture(ew, eh, c_rgb)

        mask = pygame.Surface((ew, eh), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, ew, eh), border_radius=int(min(ew, eh) * 0.34))
        grad_tex_masked = grad_tex.copy()
        grad_tex_masked.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        eye_surf.blit(grad_tex_masked, (6, 6))

        cut_rect = pygame.Rect(6 + int(ew * 0.12), 6 + int(eh * 0.84), int(ew * 0.76), int(eh * 0.34))
        pygame.draw.ellipse(eye_surf, (10, 11, 14, 255), cut_rect)

        if self.mood in ("angry", "furious"):
            slope = int(eh * (0.44 if self.mood == "furious" else 0.32))
            if side == -1:
                lid_poly = [(0, 0), (ew + 12, 0), (ew + 12, slope + 10), (0, 6)]
            else:
                lid_poly = [(0, 0), (ew + 12, 0), (ew + 12, 6), (0, slope + 10)]
            pygame.draw.polygon(eye_surf, (10, 11, 14, 255), lid_poly)
        elif self.mood in ("sad", "crying", "token_limit"):
            slope = int(eh * 0.36)
            if side == -1:
                lid_poly = [(0, 0), (ew + 12, 0), (ew + 12, 6), (0, slope + 10)]
            else:
                lid_poly = [(0, 0), (ew + 12, 0), (ew + 12, slope + 10), (0, 6)]
            pygame.draw.polygon(eye_surf, (10, 11, 14, 255), lid_poly)
        elif self.mood in ("bored", "annoyed", "smug"):
            lid_h = int(eh * (0.46 if self.mood == "bored" else 0.36))
            pygame.draw.rect(eye_surf, (10, 11, 14, 255), (0, 0, ew + 12, lid_h))

        if self.mood not in ("bored", "sleepy", "angry", "furious"):
            dot_r = max(4, int(min(ew, eh) * 0.11))
            dot_x = 6 + int(ew * 0.76)
            dot_y = 6 + int(eh * 0.22)
            pygame.draw.circle(eye_surf, (255, 255, 255, 250), (dot_x, dot_y), dot_r)

        eye_surf = pygame.transform.rotate(eye_surf, -side * 4)
        surf.blit(eye_surf, eye_surf.get_rect(center=(ex, ey)))

    def _draw_oled_mouth(self, surf: pygame.Surface, mx: int, my: int, vw: int, c_rgb: tuple):
        mw = int(vw * 0.17)

        if self.mood == "error_dead":
            pts = [(mx - mw, my), (mx - mw // 2, my - 7), (mx, my + 6), (mx + mw // 2, my - 7), (mx + mw, my)]
            _draw_glow_curve(surf, c_rgb, pts, 5)
            return

        if self.mood in ("token_limit", "crying", "sad"):
            wob = math.sin(self.t * 16.0) * (2.5 if self.mood != "sad" else 0.0)
            pts = _quad_bezier((mx - mw, my + 8), (mx, my - 7 + wob), (mx + mw, my + 8), 12)
            _draw_glow_curve(surf, c_rgb, pts, 5)
            return

        if self.mood == "bored":
            pts = _quad_bezier((mx - mw, my + 2), (mx, my + 5), (mx + mw, my - 2), 10)
            _draw_glow_curve(surf, c_rgb, pts, 5)
            return

        if self.mood in ("angry", "furious"):
            pts = _quad_bezier((mx - mw, my + 7), (mx, my - 5), (mx + mw, my + 7), 10)
            _draw_glow_curve(surf, c_rgb, pts, 6)
            return

        if self.mouth_open > 0.15:
            oh = int(6 + self.mouth_open * 16)
            ow = int(mw * (0.95 + self.mouth_open * 0.25))
            m_rect = pygame.Rect(mx - ow, my - oh // 2, ow * 2, oh)
            pygame.draw.rect(surf, (*c_rgb, 240), m_rect, border_radius=oh // 2)
            inner_r = m_rect.inflate(-6, -4)
            if inner_r.width > 4 and inner_r.height > 2:
                core_col = (min(255, c_rgb[0] + 95), min(255, c_rgb[1] + 95), min(255, c_rgb[2] + 95), 255)
                pygame.draw.rect(surf, core_col, inner_r, border_radius=max(2, inner_r.height // 2))
            return

        pts = _quad_bezier((mx - mw, my - 2), (mx, my + 10), (mx + mw, my - 2), 12)
        _draw_glow_curve(surf, c_rgb, pts, 5)


class AndroidSafeMemory:
    """Android ve PC uyumlu yazılabilir JSON hafıza yöneticisi."""

    def __init__(self):
        base_dir = os.environ.get("ANDROID_PRIVATE", os.path.dirname(os.path.abspath(__file__)))
        self.data_path = os.path.join(base_dir, "maho_data.json")
        self.io_lock = threading.Lock()
        self.data = self._default_state()
        self._dirty = False
        self.load()

    def _default_state(self) -> dict:
        return {
            "settings": {
                "provider": "groq",
                "groq_key": os.getenv("GROQ_API_KEY", DEFAULT_GROQ_KEY),
                "gemini_key": os.getenv("GEMINI_API_KEY", ""),
                "pollinations_key": DEFAULT_POLLINATIONS_KEY,
                "theme": "dark",
                "comm_mode": "full_text",
                "voice_idx": 0,
                "persona_idx": 0,
                "temp_idx": 1,
                "img_portrait": False,
                "total_tokens": 0,
            },
            "memories": [],
            "chats": [],
            "active_chat_id": None,
        }

    def file_size_kb(self) -> float:
        try:
            return os.path.getsize(self.data_path) / 1024.0
        except Exception:
            return 0.0

    def load(self):
        with self.io_lock:
            try:
                if os.path.exists(self.data_path):
                    with open(self.data_path, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    defaults = self._default_state()
                    for k, v in defaults.items():
                        loaded.setdefault(k, v)
                    for sk, sv in defaults["settings"].items():
                        loaded["settings"].setdefault(sk, sv)
                    if not loaded["settings"].get("groq_key"):
                        loaded["settings"]["groq_key"] = DEFAULT_GROQ_KEY
                    if not loaded["settings"].get("pollinations_key"):
                        loaded["settings"]["pollinations_key"] = DEFAULT_POLLINATIONS_KEY
                    self.data = loaded
            except Exception:
                self.data = self._default_state()

    def save(self, immediate: bool = False):
        if immediate:
            self._write_disk()
        else:
            if not self._dirty:
                self._dirty = True
                threading.Thread(target=self._debounced_write, daemon=True).start()

    def _debounced_write(self):
        time.sleep(0.35)
        self._dirty = False
        self._write_disk()

    def _write_disk(self):
        with self.io_lock:
            try:
                with open(self.data_path, "w", encoding="utf-8") as f:
                    json.dump(self.data, f, ensure_ascii=False)
            except Exception:
                pass

    def reset_all_memory(self):
        saved_settings = dict(self.data["settings"])
        self.data = self._default_state()
        self.data["settings"] = saved_settings
        self.save()


class TouchKeyboard:
    PUNCT_BAR = [".", ",", "?", "!", ":", ";", "-", "\"", "(", ")", "'"]
    ROWS_LOWER = [
        ["q", "w", "e", "r", "t", "y", "u", "ı", "o", "p", "ğ", "ü"],
        ["a", "s", "d", "f", "g", "h", "j", "k", "l", "ş", "i"],
        ["SHIFT", "z", "x", "c", "v", "b", "n", "m", "ö", "ç", "DEL"],
        ["123", "SPACE", "HIDE", "SEND"],
    ]
    ROWS_UPPER = [
        ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P", "Ğ", "Ü"],
        ["A", "S", "D", "F", "G", "H", "J", "K", "L", "Ş", "İ"],
        ["SHIFT", "Z", "X", "C", "V", "B", "N", "M", "Ö", "Ç", "DEL"],
        ["123", "SPACE", "HIDE", "SEND"],
    ]
    ROWS_NUM = [
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
        [".", ",", "?", "!", ":", ";", "'", "\"", "-", "_"],
        ["/", "(", ")", "[", "]", "{", "}", "@", "#", "DEL"],
        ["ABC", "SPACE", "HIDE", "SEND"],
    ]

    def __init__(self):
        self.visible = False
        self.shift = False
        self.num_mode = False
        self.anim_y = 0.0
        self.height = 274
        self.key_rects: list[tuple[pygame.Rect, str]] = []
        self.pressed_key = ""
        self.press_timer = 0.0

    def update(self, dt: float):
        target = 1.0 if self.visible else 0.0
        self.anim_y += (target - self.anim_y) * min(1.0, dt * 16.0)
        if self.press_timer > 0:
            self.press_timer = max(0.0, self.press_timer - dt)
            if self.press_timer == 0:
                self.pressed_key = ""

    def current_h(self) -> int:
        return int(self.height * self.anim_y)

    def draw(self, screen: pygame.Surface, w: int, h: int, theme: dict, font: pygame.font.Font):
        ch = self.current_h()
        if ch <= 4:
            self.key_rects.clear()
            return
        top_y = h - ch
        pygame.draw.rect(screen, theme["kb_bg"], (0, top_y, w, ch))
        pygame.draw.line(screen, theme["border"], (0, top_y), (w, top_y), 1)
        self.key_rects.clear()

        p_h = 36
        p_gap = 4
        pw = (w - 12 - p_gap * (len(self.PUNCT_BAR) - 1)) / len(self.PUNCT_BAR)
        for idx, ch_sym in enumerate(self.PUNCT_BAR):
            px = 6 + idx * (pw + p_gap)
            prect = pygame.Rect(int(px), top_y + 5, int(pw), p_h - 4)
            self.key_rects.append((prect, ch_sym))
            bg = theme["key_press"] if self.pressed_key == ch_sym else theme["panel_alt"]
            pygame.draw.rect(screen, bg, prect, border_radius=7)
            pygame.draw.rect(screen, theme["border"], prect, 1, border_radius=7)
            ps = TEXT_CACHE.render(font, ch_sym, theme["accent"])
            screen.blit(ps, ps.get_rect(center=prect.center))

        rows = self.ROWS_NUM if self.num_mode else (self.ROWS_UPPER if self.shift else self.ROWS_LOWER)
        keys_top = top_y + p_h + 8
        row_h = (self.height - p_h - 14) // 4
        for r_idx, row in enumerate(rows):
            y = keys_top + r_idx * row_h
            if r_idx < 3:
                gap = 4
                kw = (w - 12 - gap * (len(row) - 1)) / len(row)
                for c_idx, key in enumerate(row):
                    x = 6 + c_idx * (kw + gap)
                    rect = pygame.Rect(int(x), int(y), int(kw), row_h - 6)
                    self.key_rects.append((rect, key))
                    self._draw_key(screen, rect, key, theme, font)
            else:
                specs = [(row[0], 0.16), ("SPACE", 0.44), ("HIDE", 0.16), ("SEND", 0.24)]
                cur_x = 6
                usable = w - 12 - 12
                for key, ratio in specs:
                    kw = int(usable * ratio)
                    rect = pygame.Rect(cur_x, int(y), kw, row_h - 6)
                    self.key_rects.append((rect, key))
                    self._draw_key(screen, rect, key, theme, font)
                    cur_x += kw + 4

    def _draw_key(self, screen: pygame.Surface, rect: pygame.Rect, key: str, theme: dict, font: pygame.font.Font):
        bg = theme["key_press"] if self.pressed_key == key else theme["key_bg"]
        fg = theme["text"]
        label = key
        if key == "SHIFT":
            label = "SHF"
            if self.shift:
                bg = theme["accent"]
                fg = (255, 255, 255)
        elif key == "DEL":
            label = "SIL"
            bg = theme["panel_alt"]
        elif key == "SPACE":
            label = "boşluk"
        elif key == "HIDE":
            label = "GİZLE"
            bg = theme["panel_alt"]
        elif key == "SEND":
            label = "Gönder"
            bg = theme["accent"]
            fg = (255, 255, 255)
        elif key in ("123", "ABC"):
            bg = theme["panel_alt"]

        pygame.draw.rect(screen, bg, rect, border_radius=8)
        pygame.draw.rect(screen, theme["border"], rect, 1, border_radius=8)
        surf = TEXT_CACHE.render(font, label, fg)
        screen.blit(surf, surf.get_rect(center=rect.center))

    def handle_click(self, pos: tuple[int, int]) -> str | None:
        if not self.visible:
            return None
        for rect, key in self.key_rects:
            if rect.collidepoint(pos):
                self.pressed_key = key
                self.press_timer = 0.12
                if key == "SHIFT":
                    self.shift = not self.shift
                    return ""
                if key in ("123", "ABC"):
                    self.num_mode = not self.num_mode
                    return ""
                if key == "HIDE":
                    self.visible = False
                    return ""
                if key in ("DEL", "SEND", "SPACE"):
                    return key
                if self.shift and not self.num_mode:
                    self.shift = False
                return key
        return None


class MahoApp:
    def __init__(self):
        pygame.init()
        try:
            pygame.mixer.init()
        except Exception:
            pass
        pygame.key.set_repeat(350, 30)

        if HAS_ANDROID:
            try:
                request_permissions([Permission.INTERNET, Permission.RECORD_AUDIO])
            except Exception:
                pass

        self.w, self.h = 420, 860
        self.screen = pygame.display.set_mode((self.w, self.h), pygame.SCALED)
        pygame.display.set_caption("MAHO AI")
        self.clock = pygame.time.Clock()

        self.mem = AndroidSafeMemory()
        self.kb = TouchKeyboard()
        self.face = LoonaOledFace()

        self.f_logo = get_font(54, bold=True)
        self.f_title = get_font(18, bold=True)
        self.f_sub = get_font(12)
        self.f_msg = get_font(15)
        self.f_sender = get_font(12, bold=True)
        self.f_btn = get_font(13, bold=True)
        self.f_kb = get_font(14, bold=True)

        self.intro_time = 0.0
        self.intro_done = False
        self.star_trail = []

        self.ui_fade = 0.0
        self.drawer_open = False
        self.drawer_anim = 0.0
        self.drawer_tab = "chats"
        self.settings_scroll = 0
        self.active_key_field = None
        self.groq_key_buf = self.mem.data["settings"].get("groq_key", DEFAULT_GROQ_KEY)
        self.gemini_key_buf = self.mem.data["settings"].get("gemini_key", "")
        self.polli_key_buf = self.mem.data["settings"].get("pollinations_key", DEFAULT_POLLINATIONS_KEY)

        self.voice_panel_state = "closed"
        self.voice_slide_anim = 0.0
        self.mic_level = 0.0
        self.stop_record_flag = False
        self.force_send_flag = False
        self.last_heard_text = ""

        self.last_activity_ts = time.time()
        self.idle_stage = 0

        self.renaming_chat_id: str | None = None
        self.rename_buf = ""
        self.search_query = ""

        self.input_text = ""
        self.scroll_y = 0.0
        self.max_scroll = 0.0
        self.is_waiting = False
        self.is_recording = False
        self.is_speaking = False
        self.status_msg = "Hazır"
        self.lock = threading.Lock()
        self.image_cache: dict[str, pygame.Surface] = {}
        self.wrap_cache: dict[tuple[str, int], list[str]] = {}

        self.rects: dict[str, pygame.Rect] = {}
        self.chat_item_rects: list[tuple[pygame.Rect, str]] = []
        self.chat_ren_rects: list[tuple[pygame.Rect, str]] = []
        self.chat_del_rects: list[tuple[pygame.Rect, str]] = []
        self.mem_del_rects: list[tuple[pygame.Rect, int]] = []
        self.voice_rects: list[tuple[pygame.Rect, int]] = []
        self.mode_rects: list[tuple[pygame.Rect, str]] = []
        self.persona_rects: list[tuple[pygame.Rect, int]] = []
        self.temp_rects: list[tuple[pygame.Rect, int]] = []
        self.bubble_copy_rects: list[tuple[pygame.Rect, str]] = []
        self.bubble_speak_rects: list[tuple[pygame.Rect, str]] = []

        self._ensure_active_chat()
        self._preload_chat_images()

    def register_activity(self, wake_face: bool = True):
        self.last_activity_ts = time.time()
        if self.idle_stage > 0:
            self.idle_stage = 0
            if wake_face and not self.is_waiting and not self.is_speaking and not self.is_recording:
                self.face.set_mood("happy")
                self.status_msg = "Buradayım!"

    def _update_idle_boredom(self):
        if self.is_waiting or self.is_recording or self.is_speaking:
            self.last_activity_ts = time.time()
            self.idle_stage = 0
            return
        if self.face.mood in ("token_limit", "error_dead"):
            return

        idle_sec = time.time() - self.last_activity_ts
        if idle_sec >= 75.0 and self.idle_stage < 3:
            self.idle_stage = 3
            self.face.set_mood("sleepy")
            self.status_msg = "Zzz... Uyukluyor"
        elif 40.0 <= idle_sec < 75.0 and self.idle_stage < 2:
            self.idle_stage = 2
            self.face.set_mood("bored")
            self.status_msg = "Çok sıkıldım, bir şey söyle..."
        elif 20.0 <= idle_sec < 40.0 and self.idle_stage < 1:
            self.idle_stage = 1
            self.face.set_mood("curious")
            self.status_msg = "Orada mısın?"

    def _get_wrapped_cached(self, text: str, max_w: int) -> list[str]:
        key = (text, max_w)
        res = self.wrap_cache.get(key)
        if res is None:
            if len(self.wrap_cache) > 400:
                self.wrap_cache.pop(next(iter(self.wrap_cache)))
            res = wrap_text(text, self.f_msg, max_w)
            self.wrap_cache[key] = res
        return res

    def _preload_chat_images(self):
        for c in self.mem.data["chats"]:
            for m in c.get("messages", []):
                b64 = m.get("image_b64")
                mid = m.get("img_id")
                if b64 and mid and mid not in self.image_cache:
                    self._decode_surface(mid, b64)

    def _decode_surface(self, img_id: str, b64_str: str) -> pygame.Surface | None:
        if img_id in self.image_cache:
            return self.image_cache[img_id]
        try:
            raw = base64.b64decode(b64_str)
            surf = pygame.image.load(io.BytesIO(raw)).convert()
            self.image_cache[img_id] = surf
            return surf
        except Exception:
            return None

    def theme(self) -> dict:
        return THEMES.get(self.mem.data["settings"].get("theme", "dark"), THEMES["dark"])

    def current_mode_info(self) -> dict:
        mid = self.mem.data["settings"].get("comm_mode", "full_text")
        for m in COMM_MODES:
            if m["id"] == mid:
                return m
        return COMM_MODES[0]

    def cycle_comm_mode(self):
        cur = self.mem.data["settings"].get("comm_mode", "full_text")
        ids = [m["id"] for m in COMM_MODES]
        nxt = ids[(ids.index(cur) + 1) % len(ids)] if cur in ids else "full_text"
        self.mem.data["settings"]["comm_mode"] = nxt
        self.mem.save()
        self.status_msg = f"Mod: {self.current_mode_info()['short']}"
        if nxt in ("stt_only", "full_voice"):
            self.open_voice_studio(start_mic=True)

    def open_voice_studio(self, start_mic: bool = True):
        self.register_activity(wake_face=False)
        self.kb.visible = False
        self.drawer_open = False
        self.voice_panel_state = "expanded"
        if start_mic and not self.is_recording and not self.is_waiting and not self.is_speaking:
            self.start_voice_capture()

    def _ensure_active_chat(self):
        chats = self.mem.data["chats"]
        cid = self.mem.data.get("active_chat_id")
        if not chats or not any(c["id"] == cid for c in chats):
            self._new_chat(save=False)

    def _new_chat(self, save: bool = True):
        cid = str(int(time.time() * 1000))
        chat = {"id": cid, "title": "Yeni Sohbet", "messages": []}
        self.mem.data["chats"].insert(0, chat)
        self.mem.data["active_chat_id"] = cid
        self.scroll_y = 0.0
        self.search_query = ""
        if save:
            self.mem.save()

    def _delete_chat(self, cid: str):
        self.mem.data["chats"] = [c for c in self.mem.data["chats"] if c["id"] != cid]
        if self.renaming_chat_id == cid:
            self.renaming_chat_id = None
        if not self.mem.data["chats"]:
            self._new_chat(save=False)
        elif self.mem.data.get("active_chat_id") == cid:
            self.mem.data["active_chat_id"] = self.mem.data["chats"][0]["id"]
            self.scroll_y = 0.0
        self.mem.save()
        self.status_msg = "Sohbet silindi"

    def active_chat(self) -> dict:
        cid = self.mem.data.get("active_chat_id")
        for c in self.mem.data["chats"]:
            if c["id"] == cid:
                return c
        self._ensure_active_chat()
        return self.mem.data["chats"][0]

    def update_and_draw_intro(self, dt: float):
        self.intro_time += dt
        t = self.intro_time
        self.screen.fill((5, 7, 12))

        random.seed(42)
        for i in range(45):
            sx = random.randint(10, self.w - 10)
            sy = random.randint(20, self.h - 20)
            tw = int(90 + 80 * math.sin(t * 4.0 + i))
            pygame.draw.circle(self.screen, (tw, tw + 15, min(255, tw + 40)), (sx, sy), 1 if i % 3 else 2)
        random.seed()

        logo_alpha = min(255, int((t / 0.9) * 255))
        scale = 0.85 + 0.15 * min(1.0, t / 0.9)
        glow_surf = self.f_logo.render("MAHO", True, (92, 156, 255))
        main_surf = self.f_logo.render("MAHO", True, (245, 248, 255))

        gw = int(glow_surf.get_width() * scale)
        gh = int(glow_surf.get_height() * scale)
        glow_s = pygame.transform.smoothscale(glow_surf, (gw, gh))
        main_s = pygame.transform.smoothscale(main_surf, (gw, gh))
        glow_s.set_alpha(int(logo_alpha * 0.45))
        main_s.set_alpha(logo_alpha)

        cx, cy = self.w // 2, self.h // 2 - 20
        for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
            self.screen.blit(glow_s, glow_s.get_rect(center=(cx + ox, cy + oy)))
        self.screen.blit(main_s, main_s.get_rect(center=(cx, cy)))

        if 0.7 <= t <= 2.4:
            p = min(1.0, (t - 0.7) / 1.5)
            star_x = -30 + (self.w + 60) * p
            star_y = (cy + 85) - math.sin(p * math.pi) * 48
            self.star_trail.append((star_x, star_y, t))

        self.star_trail = [pt for pt in self.star_trail if t - pt[2] < 0.45]
        for tx, ty, born in self.star_trail:
            age = (t - born) / 0.45
            rad = max(1, int(6 * (1.0 - age)))
            col = (255, int(235 * (1.0 - age * 0.4)), int(160 + 95 * (1.0 - age)))
            pygame.draw.circle(self.screen, col, (int(tx), int(ty)), rad)

        if self.star_trail:
            hx, hy, _ = self.star_trail[-1]
            flare = int(18 + 10 * math.sin(t * 24))
            pygame.draw.line(self.screen, (255, 255, 255), (hx - flare, hy), (hx + flare, hy), 2)
            pygame.draw.line(self.screen, (255, 255, 255), (hx, hy - flare), (hx, hy + flare), 2)
            pygame.draw.circle(self.screen, (255, 250, 220), (int(hx), int(hy)), 7)

        if 2.1 <= t <= 2.7:
            flash_p = 1.0 - abs(t - 2.35) / 0.35
            flash_alpha = max(0, min(190, int(flash_p * 190)))
            flash_surf = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            flash_surf.fill((210, 230, 255, flash_alpha))
            self.screen.blit(flash_surf, (0, 0))

        if t >= 2.7:
            black_p = min(1.0, (t - 2.7) / 0.6)
            black_surf = pygame.Surface((self.w, self.h))
            black_surf.fill((0, 0, 0))
            black_surf.set_alpha(int(black_p * 255))
            self.screen.blit(black_surf, (0, 0))

        if t >= 3.4:
            self.intro_done = True
            self.last_activity_ts = time.time()

    def send_text(self, text_override: str | None = None):
        raw_msg = (text_override if text_override is not None else self.input_text).strip()
        if not raw_msg or self.is_waiting:
            return
        self.register_activity(wake_face=False)

        if raw_msg.lower().startswith("/ara"):
            q = raw_msg[4:].strip()
            self.search_query = q.lower()
            if text_override is None:
                self.input_text = ""
            self.status_msg = f"Arama: {q}" if q else "Arama temizlendi"
            return

        if raw_msg.lower().startswith("/ciz"):
            prompt_txt = raw_msg[4:].strip()
            if not prompt_txt:
                self.status_msg = "Örnek: /ciz uzayda kedi"
                return
            if text_override is None:
                self.input_text = ""
            chat = self.active_chat()
            if not chat["messages"]:
                chat["title"] = ("Çizim: " + prompt_txt)[:24]
            chat["messages"].append({"role": "user", "content": raw_msg})
            self.mem.save()
            self.scroll_y = 999999.0
            self.is_waiting = True
            self.face.set_mood("thinking")
            self.status_msg = "Pollinations çiziyor..."
            threading.Thread(target=self._image_worker, args=(prompt_txt,), daemon=True).start()
            return

        msg_for_ai = raw_msg
        if raw_msg.lower() == "/ozet":
            msg_for_ai = "Bu sohbette şimdiye kadar konuştuklarımızı maddeler halinde kısa ve net özetle."
        elif raw_msg.lower().startswith("/cevir "):
            target_txt = raw_msg[7:].strip()
            msg_for_ai = f"Aşağıdaki metni Türkçe ise doğal İngilizceye, yabancı dilde ise doğal Türkçeye çevir:\n{target_txt}"

        provider = self.mem.data["settings"].get("provider", "groq")
        groq_key = self.mem.data["settings"].get("groq_key", DEFAULT_GROQ_KEY).strip()
        gemini_key = self.mem.data["settings"].get("gemini_key", "").strip()

        if provider == "groq" and not groq_key:
            self.drawer_open = True
            self.drawer_tab = "settings"
            self.face.set_mood("error_dead")
            self.status_msg = "Groq API Key gir!"
            return
        if provider == "gemini" and not gemini_key:
            self.drawer_open = True
            self.drawer_tab = "settings"
            self.face.set_mood("error_dead")
            self.status_msg = "Gemini API Key gir!"
            return

        if text_override is None:
            self.input_text = ""

        chat = self.active_chat()
        if not chat["messages"]:
            chat["title"] = raw_msg[:24] + ("..." if len(raw_msg) > 24 else "")
        chat["messages"].append({"role": "user", "content": raw_msg})
        self.mem.save()
        self.scroll_y = 999999.0
        self.is_waiting = True
        self.face.set_mood("thinking")
        self.status_msg = "Düşünüyor..."

        threading.Thread(
            target=self._chat_worker,
            args=(msg_for_ai, raw_msg, provider, groq_key, gemini_key),
            daemon=True,
        ).start()

    def _image_worker(self, prompt_txt: str):
        polli_key = self.mem.data["settings"].get("pollinations_key", DEFAULT_POLLINATIONS_KEY).strip()
        is_port = self.mem.data["settings"].get("img_portrait", False)
        req_w, req_h = (512, 768) if is_port else (512, 512)
        disp_size = (180, 270) if is_port else (225, 225)

        try:
            encoded_p = urllib.parse.quote(prompt_txt)
            seed = random.randint(1, 999999)
            url = POLLINATIONS_GEN_URL.format(prompt=encoded_p, w=req_w, h=req_h, seed=seed)
            headers = {"Authorization": f"Bearer {polli_key}"} if polli_key else {}
            resp = requests.get(url, headers=headers, timeout=60)

            if resp.status_code == 200 and resp.content:
                img_id = f"img_{int(time.time()*1000)}"
                raw_surf = pygame.image.load(io.BytesIO(resp.content)).convert()
                scaled = pygame.transform.smoothscale(raw_surf, disp_size)
                self.image_cache[img_id] = scaled

                out_buf = io.BytesIO()
                pygame.image.save(scaled, out_buf, "JPG")
                b64_img = base64.b64encode(out_buf.getvalue()).decode("ascii")

                chat = self.active_chat()
                with self.lock:
                    chat["messages"].append({
                        "role": "assistant",
                        "content": f"Görsel hazır: {prompt_txt}.",
                        "img_id": img_id,
                        "image_b64": b64_img,
                    })
                    self.scroll_y = 999999.0
                self.mem.save()
                self.face.set_mood("proud")
                self.status_msg = "Hazır"
            elif resp.status_code == 429:
                self.face.set_mood("token_limit")
                raise RuntimeError("Token veya hız limiti doldu (429).")
            else:
                self.face.set_mood("error_dead")
                raise RuntimeError(f"HTTP {resp.status_code}")
        except Exception as e:
            chat = self.active_chat()
            with self.lock:
                chat["messages"].append({"role": "assistant", "content": f"[Görsel Hatası]: {e}"})
            self.status_msg = "Görsel hatası"
        finally:
            self.is_waiting = False
            self.last_activity_ts = time.time()

    def _build_system_prompt(self) -> str:
        p_idx = self.mem.data["settings"].get("persona_idx", 0) % len(PERSONAS)
        base_persona = PERSONAS[p_idx]["prompt"]
        memories = self.mem.data.get("memories", [])
        mem_block = ""
        if memories:
            mem_block = "\nKullanıcı hakkında bildiğin önemli notlar:\n- " + "\n- ".join(memories[-25:])
        allowed_moods = "neutral, happy, excited, laughing, love, proud, wink, curious, angry, furious, annoyed, sad, crying, shocked, bored, sleepy, smug, cool"
        return (
            f"{base_persona} Türkçe konuş. "
            "Kullanıcı sana hakaret eder, kızdırır veya kaba konuşursa gerçekten kız veya bozul; iltifat ederse sevin; şaka yaparsa gül. "
            f"Her cevabının EN BAŞINA sadece şu listeden uygun tek bir duygu etiketi koy: [MOOD:etiket] (Seçenekler: {allowed_moods}). "
            "KESİN KURAL: Cevaplarında ASLA emoji kullanma. "
            "Bunun yerine nokta, virgül, soru işareti, ünlem ve iki nokta gibi noktalama işaretlerini doğru kullan."
            + mem_block
        )

    def _parse_mood_and_clean(self, raw_reply: str) -> tuple[str, str]:
        detected = "happy"
        m = re.match(r"^\s*\[MOOD:([a-zA-Z_]+)\]\s*", raw_reply)
        if m:
            tag = m.group(1).lower()
            if tag in REACTION_MAP:
                detected = tag
            raw_reply = raw_reply[m.end():]
        clean = strip_emojis(raw_reply)
        return detected, clean

    def _chat_worker(self, prompt_for_ai: str, raw_user_msg: str, provider: str, groq_key: str, gemini_key: str):
        sys_prompt = self._build_system_prompt()
        chat = self.active_chat()
        history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"][-14:]]
        if history:
            history[-1]["content"] = prompt_for_ai

        t_idx = self.mem.data["settings"].get("temp_idx", 1) % len(TEMP_PRESETS)
        temp_val = TEMP_PRESETS[t_idx]["val"]

        try:
            if provider == "gemini":
                raw_reply, used_tok = self._call_gemini(sys_prompt, history, gemini_key, temp_val)
            else:
                raw_reply, used_tok = self._call_groq(sys_prompt, history, groq_key, temp_val)

            detected_mood, reply = self._parse_mood_and_clean(raw_reply)
            self.mem.data["settings"]["total_tokens"] = self.mem.data["settings"].get("total_tokens", 0) + used_tok

            with self.lock:
                chat["messages"].append({"role": "assistant", "content": reply})
                self.scroll_y = 999999.0

            if groq_key:
                self._extract_important_facts(raw_user_msg, groq_key)
            elif gemini_key:
                self._extract_facts_gemini(raw_user_msg, gemini_key)

            self.mem.save()
            self.status_msg = "Hazır"

            mode_id = self.mem.data["settings"].get("comm_mode", "full_text")
            if mode_id in ("tts_only", "full_voice"):
                self._speak_text(reply, post_mood=detected_mood, auto_listen_after=(mode_id == "full_voice"))
            else:
                self.face.set_mood(detected_mood)
                if mode_id == "stt_only":
                    self.start_voice_capture()
        except RuntimeError as re_err:
            err_str = str(re_err)
            if "429" in err_str or "rate" in err_str.lower() or "quota" in err_str.lower() or "token" in err_str.lower():
                self.face.set_mood("token_limit")
                self.status_msg = "Token doldu, bekle!"
            else:
                self.face.set_mood("error_dead")
                self.status_msg = "Hata oluştu!"
            with self.lock:
                chat["messages"].append({"role": "assistant", "content": f"[Hata]: {err_str}"})
        except Exception as e:
            self.face.set_mood("error_dead")
            with self.lock:
                chat["messages"].append({"role": "assistant", "content": f"[Hata]: {e}"})
            self.status_msg = "Bağlantı hatası"
        finally:
            self.is_waiting = False
            self.last_activity_ts = time.time()

    def _call_groq(self, sys_prompt: str, history: list[dict], api_key: str, temp_val: float) -> tuple[str, int]:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": GROQ_CHAT_MODEL,
            "messages": [{"role": "system", "content": sys_prompt}] + history,
            "temperature": temp_val,
            "max_tokens": 1024,
        }
        resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=45)
        data = resp.json()
        if resp.status_code == 200 and "choices" in data:
            tok = data.get("usage", {}).get("total_tokens", 0)
            return data["choices"][0]["message"]["content"].strip(), tok
        raise RuntimeError(f"HTTP {resp.status_code}: {data.get('error', {}).get('message', 'Bilinmeyen hata')}")

    def _call_gemini(self, sys_prompt: str, history: list[dict], api_key: str, temp_val: float) -> tuple[str, int]:
        contents = []
        for m in history:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": temp_val, "maxOutputTokens": 1024},
        }
        url = GEMINI_URL_TMPL.format(key=api_key)
        resp = requests.post(url, json=payload, timeout=45)
        data = resp.json()
        if resp.status_code == 200 and "candidates" in data:
            parts = data["candidates"][0]["content"]["parts"]
            tok = data.get("usageMetadata", {}).get("totalTokenCount", 0)
            return "".join(p.get("text", "") for p in parts).strip(), tok
        raise RuntimeError(f"HTTP {resp.status_code}: {data.get('error', {}).get('message', 'Bilinmeyen hata')}")

    def _extract_important_facts(self, user_msg: str, api_key: str):
        if len(user_msg.strip()) < 6 or user_msg.startswith("/"):
            return
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        existing = ", ".join(self.mem.data["memories"][-20:]) or "Yok"
        prompt = (
            "Aşağıdaki kullanıcı mesajında kalıcı olarak hatırlanması gereken önemli bir bilgi "
            "(isim, yaş, şehir, cihaz, proje, hedef, tercih) varsa tek kısa Türkçe cümle yaz. "
            "Emoji kullanma. Yoksa sadece YOK yaz.\n"
            f"Mevcut notlar: {existing}\nMesaj: {user_msg}"
        )
        try:
            r = requests.post(
                GROQ_CHAT_URL,
                headers=headers,
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "max_tokens": 60,
                },
                timeout=15,
            )
            if r.status_code == 200:
                fact = strip_emojis(r.json()["choices"][0]["message"]["content"]).strip('"').strip(".")
                if fact and fact.upper() != "YOK" and len(fact) <= 120 and fact not in self.mem.data["memories"]:
                    self.mem.data["memories"].append(fact)
        except Exception:
            pass

    def _extract_facts_gemini(self, user_msg: str, api_key: str):
        if len(user_msg.strip()) < 6 or user_msg.startswith("/"):
            return
        existing = ", ".join(self.mem.data["memories"][-20:]) or "Yok"
        prompt = (
            "Kullanıcı mesajında kalıcı olarak hatırlanacak önemli bir bilgi varsa tek kısa Türkçe cümle yaz, "
            "yoksa sadece YOK yaz. Emoji kullanma.\n"
            f"Mevcut notlar: {existing}\nMesaj: {user_msg}"
        )
        try:
            r = requests.post(
                GEMINI_URL_TMPL.format(key=api_key),
                json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                timeout=15,
            )
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                fact = strip_emojis(txt).strip('"').strip(".")
                if fact and fact.upper() != "YOK" and len(fact) <= 120 and fact not in self.mem.data["memories"]:
                    self.mem.data["memories"].append(fact)
        except Exception:
            pass

    def stop_speaking(self):
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
        except Exception:
            pass
        self.is_speaking = False
        self.face.set_mood("neutral")
        self.status_msg = "Ses durduruldu"
        self.last_activity_ts = time.time()

    def _speak_text(self, text: str, post_mood: str = "happy", auto_listen_after: bool = False):
        if not HAS_TTS:
            self.face.set_mood(post_mood)
            return
        clean = strip_emojis(re.sub(r"[*#`_~]", "", text))[:650]
        if not clean.strip():
            self.face.set_mood(post_mood)
            return

        def run_tts():
            self.is_speaking = True
            self.face.set_mood("speaking")
            self.status_msg = "Konuşuyor..."
            tmp_mp3 = os.path.join(tempfile.gettempdir(), f"maho_tts_{int(time.time()*1000)}.mp3")
            try:
                v_idx = self.mem.data["settings"].get("voice_idx", 0) % len(VOICES)
                v = VOICES[v_idx]

                async def synth():
                    comm = edge_tts.Communicate(clean, v["id"], rate=v["rate"], pitch=v["pitch"])
                    await comm.save(tmp_mp3)

                asyncio.run(synth())
                if not self.is_speaking:
                    return
                pygame.mixer.music.load(tmp_mp3)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy() and self.is_speaking:
                    time.sleep(0.04)
                pygame.mixer.music.unload()
            except Exception:
                pass
            finally:
                try:
                    if os.path.exists(tmp_mp3):
                        os.remove(tmp_mp3)
                except Exception:
                    pass
                was_speaking = self.is_speaking
                self.is_speaking = False
                self.face.set_mood(post_mood)
                self.last_activity_ts = time.time()
                if not self.is_waiting:
                    self.status_msg = "Hazır"
                if was_speaking and auto_listen_after and self.mem.data["settings"].get("comm_mode") == "full_voice":
                    time.sleep(0.3)
                    self.start_voice_capture()

        threading.Thread(target=run_tts, daemon=True).start()

    def _record_android_wav(self) -> io.BytesIO | None:
        AudioRecord = autoclass("android.media.AudioRecord")
        AudioFormat = autoclass("android.media.AudioFormat")
        AudioSource = autoclass("android.media.MediaRecorder$AudioSource")

        sr = 16000
        chan = AudioFormat.CHANNEL_IN_MONO
        enc = AudioFormat.ENCODING_PCM_16BIT
        min_buf = AudioRecord.getMinBufferSize(sr, chan, enc)
        buf_size = max(min_buf, 3200)

        rec = AudioRecord(AudioSource.MIC, sr, chan, enc, buf_size)
        if rec.getState() != AudioRecord.STATE_INITIALIZED:
            rec.release()
            raise RuntimeError("Mikrofon izni verilmedi")

        rec.startRecording()
        raw_chunks = []
        speech_started = False
        silence_elapsed = 0.0
        total_elapsed = 0.0
        chunk_bytes = 1600

        try:
            while not self.stop_record_flag and total_elapsed < 18.0:
                data = bytearray(chunk_bytes)
                read_len = rec.read(data, 0, chunk_bytes)
                if read_len <= 0:
                    continue
                b_slice = bytes(data[:read_len])
                samples = struct.unpack(f"<{read_len // 2}h", b_slice)
                rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) / 32768.0
                self.mic_level = min(1.0, rms * 14.0)
                total_elapsed += 0.05

                if rms > 0.02:
                    if not speech_started:
                        speech_started = True
                        self.status_msg = "Ses alındı, dinleniyor..."
                    silence_elapsed = 0.0
                    raw_chunks.append(b_slice)
                else:
                    if speech_started:
                        silence_elapsed += 0.05
                        raw_chunks.append(b_slice)
                        if silence_elapsed >= 1.25 or self.force_send_flag:
                            break
                    else:
                        raw_chunks.append(b_slice)
                        if len(raw_chunks) > 8:
                            raw_chunks.pop(0)
                        if self.force_send_flag:
                            break
        finally:
            try:
                rec.stop()
                rec.release()
            except Exception:
                pass

        if self.stop_record_flag or not speech_started or not raw_chunks:
            return None

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"".join(raw_chunks))
        buf.seek(0)
        return buf

    def _record_pc_wav(self) -> io.BytesIO | None:
        dev_info = sd.query_devices(kind="input")
        native_sr = int(dev_info.get("default_samplerate", 44100)) or 44100
        chunk_dur = 0.05
        chunk_samples = int(native_sr * chunk_dur)
        frames_list = []
        noise_samples = []
        speech_started = False
        silence_elapsed = 0.0
        total_elapsed = 0.0
        threshold = 0.015

        with sd.InputStream(samplerate=native_sr, channels=1, dtype="float32", blocksize=chunk_samples) as stream:
            while not self.stop_record_flag and total_elapsed < 18.0:
                data, _ = stream.read(chunk_samples)
                mono = data[:, 0].copy()
                rms = float(np.sqrt(np.mean(mono * mono)))
                self.mic_level = min(1.0, rms * 14.0)
                total_elapsed += chunk_dur

                if total_elapsed <= 0.35:
                    noise_samples.append(rms)
                    threshold = max(0.012, (sum(noise_samples) / len(noise_samples)) * 2.4)
                    frames_list.append(mono)
                    continue

                if rms > threshold:
                    if not speech_started:
                        speech_started = True
                        self.status_msg = "Ses alındı, dinleniyor..."
                    silence_elapsed = 0.0
                    frames_list.append(mono)
                else:
                    if speech_started:
                        silence_elapsed += chunk_dur
                        frames_list.append(mono)
                        if silence_elapsed >= 1.25 or self.force_send_flag:
                            break
                    else:
                        frames_list.append(mono)
                        if len(frames_list) > 8:
                            frames_list.pop(0)
                        if self.force_send_flag:
                            break

        if self.stop_record_flag or not speech_started or not frames_list:
            return None

        full_audio = np.concatenate(frames_list)
        target_sr = 16000
        if native_sr != target_sr:
            new_len = int(len(full_audio) * target_sr / native_sr)
            full_audio = np.interp(np.linspace(0, 1, new_len), np.linspace(0, 1, len(full_audio)), full_audio).astype(np.float32)

        pcm16 = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(target_sr)
            wf.writeframes(pcm16.tobytes())
        buf.seek(0)
        return buf

    def start_voice_capture(self):
        if self.is_waiting or self.is_recording or self.is_speaking:
            return
        groq_key = self.mem.data["settings"].get("groq_key", DEFAULT_GROQ_KEY).strip()
        if not groq_key:
            self.face.set_mood("error_dead")
            self.status_msg = "Ses için Groq Key gerekli!"
            return
        if not HAS_ANDROID and not HAS_PC_MIC:
            self.face.set_mood("error_dead")
            self.status_msg = "Mikrofon modülü yok"
            return

        self.stop_record_flag = False
        self.force_send_flag = False
        self.register_activity(wake_face=False)

        def record_vad_worker():
            self.is_recording = True
            self.face.set_mood("listening")
            self.status_msg = "Dinliyor... Konuş!"
            try:
                buf = self._record_android_wav() if HAS_ANDROID else self._record_pc_wav()
                self.mic_level = 0.0
                if buf is None:
                    self.face.set_mood("neutral")
                    self.status_msg = "Ses algılanmadı"
                    return

                self.face.set_mood("thinking")
                self.status_msg = "Ses yazıya dökülüyor..."
                r = requests.post(
                    GROQ_AUDIO_URL,
                    headers={"Authorization": f"Bearer {groq_key}"},
                    files={"file": ("voice.wav", buf, "audio/wav")},
                    data={"model": STT_MODEL, "language": "tr"},
                    timeout=30,
                )
                if r.status_code == 200:
                    said = strip_emojis(r.json().get("text", "")).strip()
                    if said:
                        self.last_heard_text = said
                        self.is_recording = False
                        self.send_text(said)
                        return
                elif r.status_code == 429:
                    self.face.set_mood("token_limit")
                    self.status_msg = "Ses kotası doldu (429)"
                    return

                self.face.set_mood("curious")
                self.status_msg = "Ses anlaşılamadı"
            except Exception as e:
                self.face.set_mood("error_dead")
                self.status_msg = f"Mikrofon: {str(e)[:22]}"
            finally:
                self.mic_level = 0.0
                self.is_recording = False
                self.last_activity_ts = time.time()

        threading.Thread(target=record_vad_worker, daemon=True).start()

    def draw_main_ui(self, dt: float):
        self._update_idle_boredom()
        self.ui_fade = min(1.0, self.ui_fade + dt * 2.5)
        self.kb.update(dt)
        self.face.update(dt, mic_level=self.mic_level, is_speaking=self.is_speaking)

        target_d = 1.0 if self.drawer_open else 0.0
        self.drawer_anim += (target_d - self.drawer_anim) * min(1.0, dt * 14.0)

        target_v = 1.0 if self.voice_panel_state == "expanded" else 0.0
        self.voice_slide_anim += (target_v - self.voice_slide_anim) * min(1.0, dt * 12.0)

        th = self.theme()
        self.screen.fill(th["bg"])
        self.rects.clear()
        self.bubble_copy_rects.clear()
        self.bubble_speak_rects.clear()

        pygame.draw.rect(self.screen, th["panel"], (0, 0, self.w, 68))
        pygame.draw.line(self.screen, th["border"], (0, 68), (self.w, 68), 1)
        pygame.draw.rect(self.screen, (5, 7, 12), (self.w // 2 - 42, 6, 84, 14), border_radius=7)

        menu_rect = pygame.Rect(12, 24, 36, 36)
        self.rects["menu"] = menu_rect
        pygame.draw.rect(self.screen, th["panel_alt"], menu_rect, border_radius=10)
        for i in range(3):
            ly = menu_rect.y + 11 + i * 7
            pygame.draw.line(self.screen, th["text"], (menu_rect.x + 9, ly), (menu_rect.right - 9, ly), 2)

        prov = self.mem.data["settings"].get("provider", "groq").upper()
        p_idx = self.mem.data["settings"].get("persona_idx", 0) % len(PERSONAS)
        self.screen.blit(TEXT_CACHE.render(self.f_title, "Maho AI", th["text"]), (56, 22))
        self.screen.blit(TEXT_CACHE.render(self.f_sub, f"{prov} • {PERSONAS[p_idx]['label']} • {self.status_msg}", th["accent"]), (56, 44))

        if self.is_speaking:
            stop_rect = pygame.Rect(self.w - 144, 24, 92, 36)
            self.rects["stop_tts"] = stop_rect
            pygame.draw.rect(self.screen, (220, 53, 69), stop_rect, border_radius=10)
            ss = TEXT_CACHE.render(self.f_sender, "SUS", (255, 255, 255))
            self.screen.blit(ss, ss.get_rect(center=stop_rect.center))
        else:
            mode_info = self.current_mode_info()
            m_rect = pygame.Rect(self.w - 144, 24, 92, 36)
            self.rects["cycle_mode"] = m_rect
            is_voice_any = mode_info["id"] != "full_text"
            pygame.draw.rect(self.screen, th["accent2"] if is_voice_any else th["panel_alt"], m_rect, border_radius=10)
            ms = TEXT_CACHE.render(self.f_sender, mode_info["short"], (255, 255, 255) if is_voice_any else th["text"])
            self.screen.blit(ms, ms.get_rect(center=m_rect.center))

        new_rect = pygame.Rect(self.w - 46, 24, 34, 36)
        self.rects["quick_new"] = new_rect
        pygame.draw.rect(self.screen, th["panel_alt"], new_rect, border_radius=10)
        nt = TEXT_CACHE.render(self.f_title, "+", th["text"])
        self.screen.blit(nt, nt.get_rect(center=new_rect.center))

        kb_h = self.kb.current_h()
        bar_h = 62
        chat_top = 72
        chat_bottom = self.h - bar_h - kb_h
        chat_rect = pygame.Rect(0, chat_top, self.w, max(80, chat_bottom - chat_top))
        self.rects["chat_area"] = chat_rect

        if self.voice_slide_anim < 0.98:
            self.screen.set_clip(chat_rect)
            chat = self.active_chat()
            msgs = chat["messages"]

            if not msgs:
                orb_y = chat_rect.centery - 55
                mini_preview = self.face.render_surface(112, self.mic_level)
                self.screen.blit(mini_preview, mini_preview.get_rect(center=(self.w // 2, orb_y)))
                w1 = TEXT_CACHE.render(self.f_title, "Merhaba, ben Maho.", th["text"])
                w2 = TEXT_CACHE.render(self.f_sub, "Sesli OLED yüz için SES tuşuna dokun • /ciz • /ozet", th["muted"])
                w3 = TEXT_CACHE.render(self.f_sub, f"Hafıza: {len(self.mem.data['memories'])} not  |  Kayıt: {self.mem.file_size_kb():.1f} KB", th["accent"])
                self.screen.blit(w1, w1.get_rect(center=(self.w // 2, orb_y + 66)))
                self.screen.blit(w2, w2.get_rect(center=(self.w // 2, orb_y + 88)))
                self.screen.blit(w3, w3.get_rect(center=(self.w // 2, orb_y + 108)))
                self.max_scroll = 0.0
            else:
                bubble_max_w = int(self.w * 0.78)
                line_h = self.f_msg.get_linesize()
                blocks = []
                total_h = 14
                for m in msgs:
                    lines = self._get_wrapped_cached(m["content"], bubble_max_w - 24)
                    img_surf = None
                    if m.get("img_id") and m.get("image_b64"):
                        img_surf = self._decode_surface(m["img_id"], m["image_b64"])
                    img_w = (img_surf.get_width() + 4) if img_surf else 0
                    img_h = (img_surf.get_height() + 10) if img_surf else 0
                    tw = max([self.f_msg.size(ln)[0] for ln in lines] + [img_w, 110])
                    bw = min(bubble_max_w, tw + 26)
                    bh = 26 + len(lines) * line_h + img_h + 10
                    blocks.append((m, lines, bw, bh, img_surf))
                    total_h += bh + 12

                self.max_scroll = max(0.0, float(total_h - chat_rect.height))
                self.scroll_y = max(0.0, min(self.scroll_y, self.max_scroll))

                cy = chat_rect.y + 12 - int(self.scroll_y)
                for m, lines, bw, bh, img_surf in blocks:
                    if cy + bh >= chat_rect.y and cy <= chat_rect.bottom:
                        is_user = m["role"] == "user"
                        bx = (self.w - bw - 12) if is_user else 12
                        brect = pygame.Rect(bx, cy, bw, bh)
                        is_match = bool(self.search_query and self.search_query in m["content"].lower())

                        pygame.draw.rect(self.screen, th["user_bubble"] if is_user else th["ai_bubble"], brect, border_radius=16)
                        pygame.draw.rect(self.screen, th["highlight"] if is_match else th["border"], brect, 2 if is_match else 1, border_radius=16)

                        sname = "Sen" if is_user else "Maho"
                        scol = th["accent"] if is_user else th["accent2"]
                        self.screen.blit(TEXT_CACHE.render(self.f_sender, sname, scol), (brect.x + 12, brect.y + 6))

                        self.bubble_copy_rects.append((brect, m["content"]))

                        if not is_user:
                            spk_r = pygame.Rect(brect.right - 44, brect.y + 5, 34, 18)
                            self.bubble_speak_rects.append((spk_r, m["content"]))
                            pygame.draw.rect(self.screen, th["panel_alt"], spk_r, border_radius=6)
                            oks = TEXT_CACHE.render(self.f_sub, "OKU", th["accent"])
                            self.screen.blit(oks, oks.get_rect(center=spk_r.center))

                        ty = brect.y + 26
                        for ln in lines:
                            self.screen.blit(TEXT_CACHE.render(self.f_msg, ln, th["text"]), (brect.x + 12, ty))
                            ty += line_h
                        if img_surf:
                            self.screen.blit(img_surf, (brect.x + 12, ty + 4))
                    cy += bh + 12

            self.screen.set_clip(None)

        if self.voice_panel_state == "minimized":
            self._draw_minimized_voice_dock(th, bar_h + kb_h)

        bar_y = self.h - bar_h - kb_h
        pygame.draw.rect(self.screen, th["panel"], (0, bar_y, self.w, bar_h))
        pygame.draw.line(self.screen, th["border"], (0, bar_y), (self.w, bar_y), 1)

        mic_rect = pygame.Rect(8, bar_y + 10, 40, 42)
        self.rects["mic"] = mic_rect
        pygame.draw.rect(self.screen, (220, 53, 69) if self.is_recording else th["panel_alt"], mic_rect, border_radius=18)
        mt = TEXT_CACHE.render(self.f_sender, "DUR" if self.is_recording else "SES", (255, 255, 255) if self.is_recording else th["text"])
        self.screen.blit(mt, mt.get_rect(center=mic_rect.center))

        img_btn = pygame.Rect(52, bar_y + 10, 40, 42)
        self.rects["img_btn"] = img_btn
        pygame.draw.rect(self.screen, th["panel_alt"], img_btn, border_radius=18)
        it = TEXT_CACHE.render(self.f_sender, "ÇİZ", th["accent2"])
        self.screen.blit(it, it.get_rect(center=img_btn.center))

        send_rect = pygame.Rect(self.w - 52, bar_y + 10, 44, 42)
        self.rects["send"] = send_rect
        pygame.draw.rect(self.screen, th["accent"], send_rect, border_radius=18)
        st = TEXT_CACHE.render(self.f_sender, "GİT", (255, 255, 255))
        self.screen.blit(st, st.get_rect(center=send_rect.center))

        input_rect = pygame.Rect(96, bar_y + 10, self.w - 154, 42)
        self.rects["input"] = input_rect
        pygame.draw.rect(self.screen, th["panel_alt"], input_rect, border_radius=18)
        pygame.draw.rect(self.screen, th["accent"] if self.kb.visible else th["border"], input_rect, 1, border_radius=18)

        shown = self.input_text if self.input_text else "Dokun ve yaz..."
        icol = th["text"] if self.input_text else th["muted"]
        while self.f_msg.size(shown)[0] > input_rect.width - 22 and len(shown) > 1:
            shown = shown[1:]
        self.screen.blit(TEXT_CACHE.render(self.f_msg, shown, icol), (input_rect.x + 12, input_rect.y + 11))

        if self.kb.visible and (pygame.time.get_ticks() // 450) % 2 == 0:
            cx = input_rect.x + 12 + (self.f_msg.size(shown)[0] if self.input_text else 0)
            pygame.draw.line(self.screen, th["accent"], (cx + 2, input_rect.y + 10), (cx + 2, input_rect.bottom - 10), 2)

        self.kb.draw(self.screen, self.w, self.h, th, self.f_kb)

        if self.voice_slide_anim > 0.01:
            self._draw_voice_studio_overlay()

        if self.drawer_anim > 0.01:
            self._draw_drawer(th)

        if self.ui_fade < 1.0:
            ov = pygame.Surface((self.w, self.h))
            ov.fill((0, 0, 0))
            ov.set_alpha(int((1.0 - self.ui_fade) * 255))
            self.screen.blit(ov, (0, 0))

    def _draw_minimized_voice_dock(self, th: dict, bottom_offset: int):
        dock_w, dock_h = 264, 68
        dx = self.w - dock_w - 12
        dy = self.h - bottom_offset - dock_h - 10
        dock_rect = pygame.Rect(dx, dy, dock_w, dock_h)
        self.rects["voice_dock_expand"] = dock_rect

        r_info = REACTION_MAP.get(self.face.mood, REACTIONS_25[0])
        pygame.draw.rect(self.screen, th["panel"], dock_rect, border_radius=20)
        pygame.draw.rect(self.screen, r_info["color"], dock_rect, 2, border_radius=20)

        mini_face = self.face.render_surface(56, self.mic_level)
        self.screen.blit(mini_face, (dx + 8, dy + 6))

        self.screen.blit(TEXT_CACHE.render(self.f_sender, f"Maho • {r_info['label']}", r_info["color"]), (dx + 70, dy + 14))
        self.screen.blit(TEXT_CACHE.render(self.f_sub, self.status_msg[:22], th["muted"]), (dx + 70, dy + 34))

        close_mini = pygame.Rect(dock_rect.right - 32, dy + 18, 24, 30)
        self.rects["voice_dock_close"] = close_mini
        pygame.draw.rect(self.screen, (185, 45, 55), close_mini, border_radius=8)
        cx_s = TEXT_CACHE.render(self.f_sender, "x", (255, 255, 255))
        self.screen.blit(cx_s, cx_s.get_rect(center=close_mini.center))

    def _draw_voice_studio_overlay(self):
        panel_h = int(self.h * 0.88)
        top_y = int(self.h - panel_h * self.voice_slide_anim)

        dim = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        dim.fill((0, 0, 0, int(170 * self.voice_slide_anim)))
        self.screen.blit(dim, (0, 0))

        sheet = pygame.Rect(0, top_y, self.w, panel_h)
        r_info = REACTION_MAP.get(self.face.mood, REACTIONS_25[0])
        pygame.draw.rect(self.screen, (12, 15, 22), sheet, border_top_left_radius=28, border_top_right_radius=28)
        pygame.draw.rect(self.screen, r_info["color"], sheet, 2, border_top_left_radius=28, border_top_right_radius=28)

        pygame.draw.rect(self.screen, (75, 88, 115), (self.w // 2 - 26, top_y + 10, 52, 5), border_radius=3)

        cyc_r = pygame.Rect(16, top_y + 24, 112, 34)
        min_r = pygame.Rect(self.w - 154, top_y + 24, 72, 34)
        cls_r = pygame.Rect(self.w - 74, top_y + 24, 58, 34)
        self.rects["voice_cycle_mood"] = cyc_r
        self.rects["voice_minimize"] = min_r
        self.rects["voice_close"] = cls_r

        pygame.draw.rect(self.screen, (24, 30, 44), cyc_r, border_radius=10)
        pygame.draw.rect(self.screen, r_info["color"], cyc_r, 1, border_radius=10)
        ct = TEXT_CACHE.render(self.f_sub, "25 Tepki Geç", r_info["color"])
        self.screen.blit(ct, ct.get_rect(center=cyc_r.center))

        pygame.draw.rect(self.screen, (30, 39, 58), min_r, border_radius=10)
        mt = TEXT_CACHE.render(self.f_sender, "Küçült", (230, 238, 250))
        self.screen.blit(mt, mt.get_rect(center=min_r.center))

        pygame.draw.rect(self.screen, (185, 45, 55), cls_r, border_radius=10)
        xt = TEXT_CACHE.render(self.f_sender, "Kapat", (255, 255, 255))
        self.screen.blit(xt, xt.get_rect(center=cls_r.center))

        badge_rect = pygame.Rect(self.w // 2 - 110, top_y + 70, 220, 30)
        pygame.draw.rect(self.screen, (22, 28, 42), badge_rect, border_radius=15)
        pygame.draw.rect(self.screen, r_info["color"], badge_rect, 1, border_radius=15)
        bs = TEXT_CACHE.render(self.f_sender, f"● {r_info['label']} ({self.face.mood})", r_info["color"])
        self.screen.blit(bs, bs.get_rect(center=badge_rect.center))

        face_surf = self.face.render_surface(268, self.mic_level)
        self.screen.blit(face_surf, face_surf.get_rect(center=(self.w // 2, top_y + 245)))

        st_surf = TEXT_CACHE.render(self.f_title, self.status_msg, (240, 246, 255))
        self.screen.blit(st_surf, st_surf.get_rect(center=(self.w // 2, top_y + 402)))

        chat = self.active_chat()
        last_line = self.last_heard_text
        if chat["messages"]:
            last_line = chat["messages"][-1]["content"]
        sub_lines = self._get_wrapped_cached(last_line or "Konuşmaya başla, sesin bitince otomatik cevap vereceğim.", self.w - 64)[:4]
        sy = top_y + 432
        for sl in sub_lines:
            ss = TEXT_CACHE.render(self.f_sub, sl, (165, 180, 208))
            self.screen.blit(ss, ss.get_rect(center=(self.w // 2, sy)))
            sy += 18

        bar_bg = pygame.Rect(60, top_y + 522, self.w - 120, 10)
        pygame.draw.rect(self.screen, (26, 33, 48), bar_bg, border_radius=5)
        fill_w = int(bar_bg.width * min(1.0, self.mic_level))
        if fill_w > 2:
            pygame.draw.rect(self.screen, r_info["color"], (bar_bg.x, bar_bg.y, fill_w, bar_bg.height), border_radius=5)

        big_mic = pygame.Rect(self.w // 2 - 86, top_y + 554, 172, 54)
        self.rects["voice_big_mic"] = big_mic
        if self.is_recording:
            btn_col, btn_txt = (220, 53, 69), "Bitti / Gönder"
        elif self.is_speaking:
            btn_col, btn_txt = (235, 120, 35), "Konuşmayı Kes"
        else:
            btn_col, btn_txt = (37, 99, 235), "Konuşmayı Başlat"

        pygame.draw.rect(self.screen, btn_col, big_mic, border_radius=27)
        bms = TEXT_CACHE.render(self.f_btn, btn_txt, (255, 255, 255))
        self.screen.blit(bms, bms.get_rect(center=big_mic.center))

        auto_loop = self.mem.data["settings"].get("comm_mode") == "full_voice"
        loop_r = pygame.Rect(self.w // 2 - 105, top_y + 622, 210, 32)
        self.rects["voice_toggle_loop"] = loop_r
        pygame.draw.rect(self.screen, (35, 134, 54) if auto_loop else (26, 33, 46), loop_r, border_radius=10)
        lt = TEXT_CACHE.render(self.f_sub, "Karşılıklı Sürekli Sohbet: AÇIK" if auto_loop else "Karşılıklı Sürekli Sohbet: KAPALI", (255, 255, 255))
        self.screen.blit(lt, lt.get_rect(center=loop_r.center))

    def _draw_drawer(self, th: dict):
        dw = int(self.w * 0.86)
        dx = int(-dw + dw * self.drawer_anim)

        dim = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        dim.fill((0, 0, 0, int(150 * self.drawer_anim)))
        self.screen.blit(dim, (0, 0))
        self.rects["drawer_backdrop"] = pygame.Rect(dx + dw, 0, self.w - (dx + dw), self.h)

        panel = pygame.Rect(dx, 0, dw, self.h)
        self.rects["drawer_panel"] = panel
        pygame.draw.rect(self.screen, th["panel"], panel)
        pygame.draw.line(self.screen, th["border"], (panel.right, 0), (panel.right, self.h), 1)

        self.screen.blit(TEXT_CACHE.render(self.f_title, "MAHO Menü", th["text"]), (dx + 16, 20))
        tok_total = self.mem.data["settings"].get("total_tokens", 0)
        sub = TEXT_CACHE.render(self.f_sub, f"Kayıt: {self.mem.file_size_kb():.1f} KB • Token: {tok_total}", th["accent"])
        self.screen.blit(sub, (dx + 16, 42))

        tabs = [("chats", "Sohbetler"), ("memory", "Hafıza"), ("settings", "Ayarlar")]
        tw = (dw - 32 - 12) // 3
        for idx, (tid, tlabel) in enumerate(tabs):
            tr = pygame.Rect(dx + 16 + idx * (tw + 6), 68, tw, 32)
            self.rects[f"tab_{tid}"] = tr
            active = self.drawer_tab == tid
            pygame.draw.rect(self.screen, th["accent"] if active else th["panel_alt"], tr, border_radius=8)
            ls = TEXT_CACHE.render(self.f_sender, tlabel, (255, 255, 255) if active else th["text"])
            self.screen.blit(ls, ls.get_rect(center=tr.center))

        self.chat_item_rects.clear()
        self.chat_ren_rects.clear()
        self.chat_del_rects.clear()
        self.mem_del_rects.clear()
        self.voice_rects.clear()
        self.mode_rects.clear()
        self.persona_rects.clear()
        self.temp_rects.clear()

        if self.drawer_tab == "chats":
            nb = pygame.Rect(dx + 16, 112, dw - 32, 36)
            self.rects["drawer_new_chat"] = nb
            pygame.draw.rect(self.screen, th["panel_alt"], nb, border_radius=9)
            pygame.draw.rect(self.screen, th["accent"], nb, 1, border_radius=9)
            ns = TEXT_CACHE.render(self.f_btn, "+ Yeni Sohbet Başlat", th["accent"])
            self.screen.blit(ns, ns.get_rect(center=nb.center))

            y = 158
            if self.renaming_chat_id:
                rbox = pygame.Rect(dx + 16, y, dw - 92, 34)
                rok = pygame.Rect(rbox.right + 6, y, 54, 34)
                self.rects["rename_save"] = rok
                pygame.draw.rect(self.screen, th["panel_alt"], rbox, border_radius=8)
                pygame.draw.rect(self.screen, th["accent"], rbox, 1, border_radius=8)
                self.screen.blit(TEXT_CACHE.render(self.f_sub, self.rename_buf or "Yeni ad yaz...", th["text"]), (rbox.x + 8, rbox.y + 9))
                pygame.draw.rect(self.screen, th["accent"], rok, border_radius=8)
                oks = TEXT_CACHE.render(self.f_sender, "Tamam", (255, 255, 255))
                self.screen.blit(oks, oks.get_rect(center=rok.center))
                y += 42

            for c in self.mem.data["chats"][:11]:
                cr = pygame.Rect(dx + 16, y, dw - 102, 40)
                ren_r = pygame.Rect(cr.right + 5, y + 4, 32, 32)
                del_r = pygame.Rect(ren_r.right + 5, y + 4, 30, 32)

                self.chat_item_rects.append((cr, c["id"]))
                self.chat_ren_rects.append((ren_r, c["id"]))
                self.chat_del_rects.append((del_r, c["id"]))

                is_act = c["id"] == self.mem.data.get("active_chat_id")
                pygame.draw.rect(self.screen, th["user_bubble"] if is_act else th["panel_alt"], cr, border_radius=9)
                self.screen.blit(TEXT_CACHE.render(self.f_sub, c.get("title", "Sohbet")[:22], th["text"]), (cr.x + 10, cr.y + 12))

                pygame.draw.rect(self.screen, th["panel_alt"], ren_r, border_radius=8)
                pygame.draw.rect(self.screen, th["border"], ren_r, 1, border_radius=8)
                rtxt = TEXT_CACHE.render(self.f_sub, "Ad", th["accent"])
                self.screen.blit(rtxt, rtxt.get_rect(center=ren_r.center))

                pygame.draw.rect(self.screen, (165, 42, 52), del_r, border_radius=8)
                dtxt = TEXT_CACHE.render(self.f_btn, "x", (255, 255, 255))
                self.screen.blit(dtxt, dtxt.get_rect(center=del_r.center))
                y += 46

        elif self.drawer_tab == "memory":
            mems = self.mem.data["memories"]
            self.screen.blit(TEXT_CACHE.render(self.f_sub, f"Otomatik süzülen önemli bilgiler ({len(mems)}):", th["muted"]), (dx + 16, 112))

            rst = pygame.Rect(dx + 16, self.h - 50, dw - 32, 36)
            self.rects["reset_mem"] = rst
            pygame.draw.rect(self.screen, (185, 45, 55), rst, border_radius=9)
            rs = TEXT_CACHE.render(self.f_btn, "Tüm Hafızayı Sıfırla (0 Bilgi)", (255, 255, 255))
            self.screen.blit(rs, rs.get_rect(center=rst.center))

            if not mems:
                self.screen.blit(TEXT_CACHE.render(self.f_msg, "Henüz kayıtlı bilgi yok.", th["muted"]), (dx + 16, 148))
                self.screen.blit(TEXT_CACHE.render(self.f_sub, "Konuştukça önemli notlar otomatik süzülür.", th["muted"]), (dx + 16, 172))
            else:
                y = 138
                for idx, item in enumerate(mems[-11:]):
                    real_idx = len(mems) - len(mems[-11:]) + idx
                    mr = pygame.Rect(dx + 16, y, dw - 32, 42)
                    pygame.draw.rect(self.screen, th["panel_alt"], mr, border_radius=8)
                    short = item[:33] + ("..." if len(item) > 33 else "")
                    self.screen.blit(TEXT_CACHE.render(self.f_sub, "- " + short, th["text"]), (mr.x + 10, mr.y + 13))
                    dr = pygame.Rect(mr.right - 30, mr.y + 7, 24, 28)
                    self.mem_del_rects.append((dr, real_idx))
                    self.screen.blit(TEXT_CACHE.render(self.f_btn, "x", (230, 80, 80)), (dr.x + 7, dr.y + 4))
                    y += 48

        elif self.drawer_tab == "settings":
            clip_area = pygame.Rect(dx, 106, dw, self.h - 110)
            self.screen.set_clip(clip_area)
            y = 108 - self.settings_scroll
            half_w = (dw - 38) // 2

            th_btn = pygame.Rect(dx + 16, y, half_w, 30)
            img_btn = pygame.Rect(dx + 22 + half_w, y, half_w, 30)
            self.rects["toggle_theme"] = th_btn
            self.rects["toggle_img_ratio"] = img_btn
            pygame.draw.rect(self.screen, th["panel_alt"], th_btn, border_radius=8)
            pygame.draw.rect(self.screen, th["panel_alt"], img_btn, border_radius=8)
            is_dark = self.mem.data["settings"].get("theme") == "dark"
            is_port = self.mem.data["settings"].get("img_portrait", False)
            self.screen.blit(TEXT_CACHE.render(self.f_sub, "Karanlık Mod" if is_dark else "Aydınlık Mod", th["text"]), (th_btn.x + 10, th_btn.y + 8))
            self.screen.blit(TEXT_CACHE.render(self.f_sub, "Çizim: 9:16 Dikey" if is_port else "Çizim: 1:1 Kare", th["accent2"]), (img_btn.x + 10, img_btn.y + 8))
            y += 38

            prov = self.mem.data["settings"].get("provider", "groq")
            g_sel = pygame.Rect(dx + 16, y, half_w, 30)
            m_sel = pygame.Rect(dx + 22 + half_w, y, half_w, 30)
            self.rects["prov_groq"] = g_sel
            self.rects["prov_gemini"] = m_sel
            pygame.draw.rect(self.screen, th["accent"] if prov == "groq" else th["panel_alt"], g_sel, border_radius=8)
            pygame.draw.rect(self.screen, th["accent"] if prov == "gemini" else th["panel_alt"], m_sel, border_radius=8)
            gs = TEXT_CACHE.render(self.f_sender, "Groq (120B)", (255, 255, 255) if prov == "groq" else th["text"])
            ms = TEXT_CACHE.render(self.f_sender, "Gemini (2.5)", (255, 255, 255) if prov == "gemini" else th["text"])
            self.screen.blit(gs, gs.get_rect(center=g_sel.center))
            self.screen.blit(ms, ms.get_rect(center=m_sel.center))
            y += 36

            key_specs = [
                ("groq_box", "groq", "Groq", self.groq_key_buf, "gsk_..."),
                ("gemini_box", "gemini", "Gemini", self.gemini_key_buf, "AIza..."),
                ("polli_box", "polli", "Pollinations", self.polli_key_buf, "sk_..."),
            ]
            for rname, fkey, label, buf_val, ph in key_specs:
                kb = pygame.Rect(dx + 16, y, dw - 32, 30)
                self.rects[rname] = kb
                pygame.draw.rect(self.screen, th["panel_alt"], kb, border_radius=8)
                pygame.draw.rect(self.screen, th["accent"] if self.active_key_field == fkey else th["border"], kb, 1, border_radius=8)
                disp = f"{label}: {buf_val[:8]}...{buf_val[-4:]}" if len(buf_val) > 14 else f"{label}: {buf_val or ph}"
                self.screen.blit(TEXT_CACHE.render(self.f_sub, disp, th["text"]), (kb.x + 10, kb.y + 7))
                y += 35

            save_api = pygame.Rect(dx + 16, y, dw - 32, 30)
            self.rects["save_api"] = save_api
            pygame.draw.rect(self.screen, th["accent"], save_api, border_radius=8)
            sa = TEXT_CACHE.render(self.f_btn, "API Anahtarlarını Kaydet", (255, 255, 255))
            self.screen.blit(sa, sa.get_rect(center=save_api.center))
            y += 38

            self.screen.blit(TEXT_CACHE.render(self.f_sender, "Kişilik Modu:", th["muted"]), (dx + 16, y))
            y += 17
            cur_p = self.mem.data["settings"].get("persona_idx", 0)
            for idx, p in enumerate(PERSONAS):
                pr = pygame.Rect(dx + 16 + (idx % 2) * (half_w + 6), y + (idx // 2) * 31, half_w, 27)
                self.persona_rects.append((pr, idx))
                sel = idx == cur_p
                pygame.draw.rect(self.screen, th["accent"] if sel else th["panel_alt"], pr, border_radius=7)
                pl = TEXT_CACHE.render(self.f_sub, p["label"], (255, 255, 255) if sel else th["text"])
                self.screen.blit(pl, pl.get_rect(center=pr.center))
            y += 68

            self.screen.blit(TEXT_CACHE.render(self.f_sender, "Yanıt Tarzı:", th["muted"]), (dx + 16, y))
            y += 17
            cur_t = self.mem.data["settings"].get("temp_idx", 1)
            tw3 = (dw - 44) // 3
            for idx, tp in enumerate(TEMP_PRESETS):
                tr = pygame.Rect(dx + 16 + idx * (tw3 + 6), y, tw3, 27)
                self.temp_rects.append((tr, idx))
                sel = idx == cur_t
                pygame.draw.rect(self.screen, th["accent2"] if sel else th["panel_alt"], tr, border_radius=7)
                tl = TEXT_CACHE.render(self.f_sub, tp["label"], (255, 255, 255) if sel else th["text"])
                self.screen.blit(tl, tl.get_rect(center=tr.center))
            y += 35

            self.screen.blit(TEXT_CACHE.render(self.f_sender, "4 İletişim Modu:", th["muted"]), (dx + 16, y))
            y += 17
            cur_mode = self.mem.data["settings"].get("comm_mode", "full_text")
            for idx, m in enumerate(COMM_MODES):
                mr = pygame.Rect(dx + 16 + (idx % 2) * (half_w + 6), y + (idx // 2) * 31, half_w, 27)
                self.mode_rects.append((mr, m["id"]))
                sel = m["id"] == cur_mode
                pygame.draw.rect(self.screen, th["accent2"] if sel else th["panel_alt"], mr, border_radius=7)
                ml = TEXT_CACHE.render(self.f_sub, m["short"], (255, 255, 255) if sel else th["text"])
                self.screen.blit(ml, ml.get_rect(center=mr.center))
            y += 68

            self.screen.blit(TEXT_CACHE.render(self.f_sender, "İnsansı Sesler (2 Kadın / 2 Erkek):", th["muted"]), (dx + 16, y))
            y += 17
            cur_v = self.mem.data["settings"].get("voice_idx", 0)
            for idx, v in enumerate(VOICES):
                vr = pygame.Rect(dx + 16, y, dw - 32, 28)
                self.voice_rects.append((vr, idx))
                sel = idx == cur_v
                pygame.draw.rect(self.screen, th["user_bubble"] if sel else th["panel_alt"], vr, border_radius=7)
                pygame.draw.rect(self.screen, th["accent"] if sel else th["border"], vr, 1, border_radius=7)
                mark = "[x] " if sel else "[ ] "
                self.screen.blit(TEXT_CACHE.render(self.f_sub, mark + v["label"], th["text"]), (vr.x + 10, vr.y + 6))
                y += 32

            self.screen.set_clip(None)

    def handle_click(self, pos: tuple[int, int]):
        self.register_activity(wake_face=True)
        if not self.intro_done:
            self.intro_done = True
            return

        if self.drawer_open:
            if "drawer_backdrop" in self.rects and self.rects["drawer_backdrop"].collidepoint(pos):
                self.drawer_open = False
                self.active_key_field = None
                self.renaming_chat_id = None
                return
            for tid in ("chats", "memory", "settings"):
                if f"tab_{tid}" in self.rects and self.rects[f"tab_{tid}"].collidepoint(pos):
                    self.drawer_tab = tid
                    self.active_key_field = None
                    self.renaming_chat_id = None
                    return
            if self.drawer_tab == "chats":
                if "drawer_new_chat" in self.rects and self.rects["drawer_new_chat"].collidepoint(pos):
                    self._new_chat()
                    self.drawer_open = False
                    return
                if "rename_save" in self.rects and self.rects["rename_save"].collidepoint(pos) and self.renaming_chat_id:
                    for c in self.mem.data["chats"]:
                        if c["id"] == self.renaming_chat_id and self.rename_buf.strip():
                            c["title"] = self.rename_buf.strip()[:28]
                    self.mem.save()
                    self.renaming_chat_id = None
                    self.status_msg = "Sohbet adı güncellendi"
                    return
                for ren_r, cid in self.chat_ren_rects:
                    if ren_r.collidepoint(pos):
                        self.renaming_chat_id = cid
                        for c in self.mem.data["chats"]:
                            if c["id"] == cid:
                                self.rename_buf = c.get("title", "")
                        return
                for del_r, cid in self.chat_del_rects:
                    if del_r.collidepoint(pos):
                        self._delete_chat(cid)
                        return
                for cr, cid in self.chat_item_rects:
                    if cr.collidepoint(pos):
                        self.mem.data["active_chat_id"] = cid
                        self.mem.save()
                        self.scroll_y = 999999.0
                        self.drawer_open = False
                        return
            elif self.drawer_tab == "memory":
                if "reset_mem" in self.rects and self.rects["reset_mem"].collidepoint(pos):
                    self.mem.reset_all_memory()
                    self.status_msg = "Hafıza sıfırlandı"
                    return
                for dr, r_idx in self.mem_del_rects:
                    if dr.collidepoint(pos) and 0 <= r_idx < len(self.mem.data["memories"]):
                        self.mem.data["memories"].pop(r_idx)
                        self.mem.save()
                        return
            elif self.drawer_tab == "settings":
                if "toggle_theme" in self.rects and self.rects["toggle_theme"].collidepoint(pos):
                    cur = self.mem.data["settings"].get("theme", "dark")
                    self.mem.data["settings"]["theme"] = "light" if cur == "dark" else "dark"
                    self.mem.save()
                    return
                if "toggle_img_ratio" in self.rects and self.rects["toggle_img_ratio"].collidepoint(pos):
                    cur_p = self.mem.data["settings"].get("img_portrait", False)
                    self.mem.data["settings"]["img_portrait"] = not cur_p
                    self.mem.save()
                    return
                if "prov_groq" in self.rects and self.rects["prov_groq"].collidepoint(pos):
                    self.mem.data["settings"]["provider"] = "groq"
                    self.mem.save()
                    return
                if "prov_gemini" in self.rects and self.rects["prov_gemini"].collidepoint(pos):
                    self.mem.data["settings"]["provider"] = "gemini"
                    self.mem.save()
                    return
                for rname, fkey in (("groq_box", "groq"), ("gemini_box", "gemini"), ("polli_box", "polli")):
                    if rname in self.rects and self.rects[rname].collidepoint(pos):
                        self.active_key_field = fkey
                        self.kb.visible = True
                        return
                if "save_api" in self.rects and self.rects["save_api"].collidepoint(pos):
                    self.mem.data["settings"]["groq_key"] = self.groq_key_buf.strip()
                    self.mem.data["settings"]["gemini_key"] = self.gemini_key_buf.strip()
                    self.mem.data["settings"]["pollinations_key"] = self.polli_key_buf.strip()
                    self.mem.save()
                    self.active_key_field = None
                    self.kb.visible = False
                    self.status_msg = "API anahtarları kaydedildi"
                    return
                for pr, pidx in self.persona_rects:
                    if pr.collidepoint(pos):
                        self.mem.data["settings"]["persona_idx"] = pidx
                        self.mem.save()
                        return
                for tr, tidx in self.temp_rects:
                    if tr.collidepoint(pos):
                        self.mem.data["settings"]["temp_idx"] = tidx
                        self.mem.save()
                        return
                for mr, mid in self.mode_rects:
                    if mr.collidepoint(pos):
                        self.mem.data["settings"]["comm_mode"] = mid
                        self.mem.save()
                        self.status_msg = f"Mod: {self.current_mode_info()['short']}"
                        return
                for vr, v_idx in self.voice_rects:
                    if vr.collidepoint(pos):
                        self.mem.data["settings"]["voice_idx"] = v_idx
                        self.mem.save()
                        self._speak_text("Merhaba, ben Maho. Sesim şu an bu şekilde.")
                        return
            return

        if self.voice_panel_state == "expanded":
            if "voice_minimize" in self.rects and self.rects["voice_minimize"].collidepoint(pos):
                self.voice_panel_state = "minimized"
                return
            if "voice_close" in self.rects and self.rects["voice_close"].collidepoint(pos):
                self.stop_record_flag = True
                self.voice_panel_state = "closed"
                return
            if "voice_cycle_mood" in self.rects and self.rects["voice_cycle_mood"].collidepoint(pos):
                ids = [r["id"] for r in REACTIONS_25]
                nxt = ids[(ids.index(self.face.mood) + 1) % len(ids)] if self.face.mood in ids else "neutral"
                self.face.set_mood(nxt)
                return
            if "voice_big_mic" in self.rects and self.rects["voice_big_mic"].collidepoint(pos):
                if self.is_recording:
                    self.force_send_flag = True
                elif self.is_speaking:
                    self.stop_speaking()
                else:
                    self.start_voice_capture()
                return
            if "voice_toggle_loop" in self.rects and self.rects["voice_toggle_loop"].collidepoint(pos):
                cur_m = self.mem.data["settings"].get("comm_mode", "full_text")
                nxt_m = "full_text" if cur_m == "full_voice" else "full_voice"
                self.mem.data["settings"]["comm_mode"] = nxt_m
                self.mem.save()
                if nxt_m == "full_voice" and not self.is_recording and not self.is_waiting:
                    self.start_voice_capture()
                return
            return

        if self.voice_panel_state == "minimized":
            if "voice_dock_close" in self.rects and self.rects["voice_dock_close"].collidepoint(pos):
                self.stop_record_flag = True
                self.voice_panel_state = "closed"
                return
            if "voice_dock_expand" in self.rects and self.rects["voice_dock_expand"].collidepoint(pos):
                self.voice_panel_state = "expanded"
                self.kb.visible = False
                return

        kb_hit = self.kb.handle_click(pos)
        if kb_hit is not None:
            if kb_hit == "DEL":
                self.input_text = self.input_text[:-1]
            elif kb_hit == "SPACE":
                self.input_text += " "
            elif kb_hit == "SEND":
                self.kb.visible = False
                self.send_text()
            elif kb_hit:
                self.input_text += kb_hit
            return

        if "menu" in self.rects and self.rects["menu"].collidepoint(pos):
            self.drawer_open = True
            self.kb.visible = False
            return
        if "stop_tts" in self.rects and self.rects["stop_tts"].collidepoint(pos):
            self.stop_speaking()
            return
        if "cycle_mode" in self.rects and self.rects["cycle_mode"].collidepoint(pos):
            self.cycle_comm_mode()
            return
        if "quick_new" in self.rects and self.rects["quick_new"].collidepoint(pos):
            self._new_chat()
            return
        if "img_btn" in self.rects and self.rects["img_btn"].collidepoint(pos):
            if not self.input_text.lower().startswith("/ciz"):
                self.input_text = "/ciz " + self.input_text
            self.kb.visible = True
            return
        if "input" in self.rects and self.rects["input"].collidepoint(pos):
            self.kb.visible = True
            return
        if "send" in self.rects and self.rects["send"].collidepoint(pos):
            self.kb.visible = False
            self.send_text()
            return
        if "mic" in self.rects and self.rects["mic"].collidepoint(pos):
            self.open_voice_studio(start_mic=True)
            return

        for spk_r, content_txt in self.bubble_speak_rects:
            if spk_r.collidepoint(pos):
                self._speak_text(content_txt)
                return
        for cpy_r, content_txt in self.bubble_copy_rects:
            if cpy_r.collidepoint(pos):
                try:
                    pygame.scrap.init()
                    pygame.scrap.put(pygame.SCRAP_TEXT, content_txt.encode("utf-8"))
                except Exception:
                    pass
                self.status_msg = "Mesaj kopyalandı"
                return

        if "chat_area" in self.rects and self.rects["chat_area"].collidepoint(pos):
            self.kb.visible = False

    def run(self):
        running = True
        drag_start_y = None
        while running:
            dt = self.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEWHEEL:
                    self.register_activity(wake_face=False)
                    if self.drawer_open and self.drawer_tab == "settings":
                        self.settings_scroll = max(0, min(140, self.settings_scroll - event.y * 24))
                    elif self.voice_panel_state != "expanded":
                        self.scroll_y -= event.y * 38
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    drag_start_y = event.pos[1]
                    self.handle_click(event.pos)
                elif event.type == pygame.MOUSEMOTION and drag_start_y is not None and event.buttons[0]:
                    dy = event.pos[1] - drag_start_y
                    if abs(dy) > 4:
                        if self.drawer_open and self.drawer_tab == "settings":
                            self.settings_scroll = max(0, min(140, self.settings_scroll - dy))
                        elif not self.drawer_open and self.voice_panel_state != "expanded":
                            self.scroll_y -= dy
                        drag_start_y = event.pos[1]
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    drag_start_y = None
                elif event.type == pygame.KEYDOWN:
                    self.register_activity(wake_face=True)
                    if self.renaming_chat_id:
                        if event.key == pygame.K_RETURN:
                            for c in self.mem.data["chats"]:
                                if c["id"] == self.renaming_chat_id and self.rename_buf.strip():
                                    c["title"] = self.rename_buf.strip()[:28]
                            self.mem.save()
                            self.renaming_chat_id = None
                        elif event.key == pygame.K_BACKSPACE:
                            self.rename_buf = self.rename_buf[:-1]
                        elif event.unicode and event.unicode.isprintable():
                            self.rename_buf += event.unicode
                    elif self.active_key_field:
                        buf_attr = {"groq": "groq_key_buf", "gemini": "gemini_key_buf", "polli": "polli_key_buf"}[self.active_key_field]
                        cur_val = getattr(self, buf_attr)
                        if event.key == pygame.K_RETURN:
                            self.mem.data["settings"]["groq_key"] = self.groq_key_buf.strip()
                            self.mem.data["settings"]["gemini_key"] = self.gemini_key_buf.strip()
                            self.mem.data["settings"]["pollinations_key"] = self.polli_key_buf.strip()
                            self.mem.save()
                            self.active_key_field = None
                        elif event.key == pygame.K_BACKSPACE:
                            setattr(self, buf_attr, cur_val[:-1])
                        elif event.unicode and event.unicode.isprintable():
                            setattr(self, buf_attr, cur_val + event.unicode)
                    else:
                        if event.key == pygame.K_RETURN:
                            self.kb.visible = False
                            self.send_text()
                        elif event.key == pygame.K_BACKSPACE:
                            self.input_text = self.input_text[:-1]
                        elif event.unicode and event.unicode.isprintable():
                            self.input_text += event.unicode

            if not self.intro_done:
                self.update_and_draw_intro(dt)
            else:
                self.draw_main_ui(dt)

            pygame.display.flip()

        self.mem.save(immediate=True)
        pygame.quit()


if __name__ == "__main__":
    MahoApp().run()
