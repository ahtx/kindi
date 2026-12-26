"""Image parts of API messages -> image bytes, under the request limits.

Accepted shapes:
  Chat Completions   {"type": "image_url", "image_url": {"url": "data:image/png;base64,...", "detail": "auto"}}
                     (also "image_url": "<url>" as a bare string)
  Responses          {"type": "input_image", "image_url": "data:...", "detail": "auto"}
  Messages API       {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}
                     or {"type": "image", "source": {"type": "url", "url": "..."}}

Remote http(s) URLs are fetched only with KINDI_IMAGE_URLS=1 (off by default: a server must not be made to fetch
arbitrary addresses), with a size cap, a timeout and at most 3 redirects. file:// and other schemes are never read.

Limits (env, defaults): KINDI_IMAGE_MAX_COUNT 8 per request, KINDI_IMAGE_MAX_MB 20 per image, KINDI_IMAGE_MAX_TOTAL_MB
50 per request. Every refusal raises ImagePartError, which the API layers turn into a 400."""
import base64
import binascii
import os
import re

DETAILS = ("auto", "low", "high")


class ImagePartError(ValueError):
    pass


class Limits(object):
    def __init__(self, max_count=None, max_mb=None, max_total_mb=None, urls=None):
        if max_count is None:
            max_count = os.environ.get("KINDI_IMAGE_MAX_COUNT", "8")
        if max_mb is None:
            max_mb = os.environ.get("KINDI_IMAGE_MAX_MB", "20")
        if max_total_mb is None:
            max_total_mb = os.environ.get("KINDI_IMAGE_MAX_TOTAL_MB", "50")
        if urls is None:
            urls = os.environ.get("KINDI_IMAGE_URLS", "0") == "1"
        self.max_count = int(max_count)
        self.max_bytes = int(float(max_mb) * 2 ** 20)
        self.max_total = int(float(max_total_mb) * 2 ** 20)
        self.urls = bool(urls)


class ImageRef(object):
    """one image of a message: its bytes and the requested detail"""
    def __init__(self, data, detail="auto", media_type=None):
        self.data, self.detail, self.media_type = data, detail, media_type

    def __repr__(self):
        return "ImageRef(%d bytes, %s)" % (len(self.data), self.detail)


def is_image_part(p):
    return isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image")


_DATA = re.compile(r"^data:([\w.+/-]*)((?:;[\w=.+-]+)*?)(;base64)?,(.*)$", re.S)


def _b64(s, limits):
    s = s.strip()
    if len(s) * 3 // 4 > limits.max_bytes + 3:
        raise ImagePartError("image is larger than %d MB" % (limits.max_bytes >> 20))
    try:
        return base64.b64decode(s, validate=False)
    except (binascii.Error, ValueError):
        raise ImagePartError("image data is not valid base64")


def _from_url(url, limits):
    m = _DATA.match(url)
    if m:
        mt, _, is64, payload = m.groups()
        if not is64:
            raise ImagePartError("data: image URLs must be base64")
        return _b64(payload, limits), (mt or None)
    low = url.lower()
    if low.startswith(("http://", "https://")):
        if not limits.urls:
            raise ImagePartError("remote image URLs are off on this server (send the image as a data: URL, or start "
                                 "Kindi with KINDI_IMAGE_URLS=1)")
        return fetch(url, limits), None
    raise ImagePartError("unsupported image URL scheme (data: or http(s) only)")


def fetch(url, limits, timeout=10.0, redirects=3):
    """GET an http(s) image with a size cap, a timeout and a redirect limit (only when the server allows URLs)"""
    import urllib.error
    import urllib.request

    class _Redir(urllib.request.HTTPRedirectHandler):
        n = 0

        def redirect_request(self, req, fp, code, msg, hdrs, newurl):
            _Redir.n += 1
            if _Redir.n > redirects or not newurl.lower().startswith(("http://", "https://")):
                raise ImagePartError("too many or unsafe redirects for the image URL")
            return urllib.request.HTTPRedirectHandler.redirect_request(self, req, fp, code, msg, hdrs, newurl)
    op = urllib.request.build_opener(_Redir)
    try:
        with op.open(urllib.request.Request(url, headers={"User-Agent": "kindi"}), timeout=timeout) as r:
            data = r.read(limits.max_bytes + 1)
    except ImagePartError:
        raise
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ImagePartError("cannot fetch the image URL: %s" % e)
    if len(data) > limits.max_bytes:
        raise ImagePartError("image is larger than %d MB" % (limits.max_bytes >> 20))
    return data


def image_of(p, limits):
    """an image part -> ImageRef"""
    t = p.get("type")
    detail = "auto"
    if t in ("image_url", "input_image"):
        u = p.get("image_url")
        if isinstance(u, dict):
            detail = u.get("detail", "auto") or "auto"
            u = u.get("url")
        detail = p.get("detail", detail) or detail
        if not isinstance(u, str) or not u:
            raise ImagePartError("image part without a URL" + (" (file_id images are not supported)"
                                                              if p.get("file_id") else ""))
        data, mt = _from_url(u, limits)
    elif t == "image":
        src = p.get("source") or {}
        st = src.get("type")
        if st == "base64":
            data, mt = _b64(src.get("data") or "", limits), src.get("media_type")
        elif st == "url":
            data, mt = _from_url(src.get("url") or "", limits)
        else:
            raise ImagePartError("unsupported image source type %r" % st)
    else:
        raise ImagePartError("not an image part")
    if detail not in DETAILS:
        raise ImagePartError("detail must be one of %s" % ", ".join(DETAILS))
    if not data:
        raise ImagePartError("empty image")
    if len(data) > limits.max_bytes:
        raise ImagePartError("image is larger than %d MB" % (limits.max_bytes >> 20))
    return ImageRef(data, detail, mt)


def collect(messages, limits=None):
    """every image of the messages, in order: [(message index, part index, ImageRef)], with the count and total
    limits checked"""
    limits = limits or Limits()
    out, total = [], 0
    for i, m in enumerate(messages or ()):
        c = m.get("content") if isinstance(m, dict) else None
        if not isinstance(c, list):
            continue
        for j, p in enumerate(c):
            if not is_image_part(p):
                continue
            if len(out) >= limits.max_count:
                raise ImagePartError("more than %d images in the request" % limits.max_count)
            r = image_of(p, limits)
            total += len(r.data)
            if total > limits.max_total:
                raise ImagePartError("images total more than %d MB" % (limits.max_total >> 20))
            out.append((i, j, r))
    return out


def has_images(messages):
    for m in messages or ():
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(is_image_part(p) for p in c):
            return True
    return False
