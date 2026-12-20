"""mac only: fake raspberry pins. every gpiozero device shows up in the browser - inputs as buttons to hold,
outputs as lamps, neopixel strips as coloured dots. imported first by hardware.py, does nothing on the pi."""
import sys

PORT = 8027

if sys.platform != "linux":
    import json, os, threading, time, types, webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from gpiozero import Device
    from gpiozero.pins.mock import MockFactory, MockPWMPin

    Device.pin_factory = MockFactory(pin_class=MockPWMPin)
    strips = []
    seen = threading.Event()  # a browser tab is already watching (left over from the last run)

    class NeoPixel(list):
        """stands in for neopixel.NeoPixel: a list of (r, g, b)"""
        def __init__(self, pin, n, brightness=1.0, **kwargs):
            super().__init__([(0, 0, 0)] * n)
            self.brightness = brightness
            strips.append(self)
        def fill(self, color): self[:] = [color] * len(self)
        def show(self): pass
        def deinit(self): self.fill((0, 0, 0))

    class Board(types.ModuleType):
        def __getattr__(self, pin): return pin  # board.D18 -> "D18"

    sys.modules["board"] = Board("board")
    sys.modules["neopixel"] = types.SimpleNamespace(NeoPixel=NeoPixel, RGB="RGB", GRB="GRB", RGBW="RGBW", GRBW="GRBW")

    def names():
        """pin -> the variable name it has in hardware.py"""
        hardware = sys.modules.get("hardware") or sys.modules["__main__"]
        return {device.pin: name for name, device in vars(hardware).items() if isinstance(device, Device) and getattr(device, "pin", None)}

    def state():
        known = names()
        pins = [{"pin": info.name, "name": known.get(pin, info.name), "input": pin.function == "input",
                 "on": float(pin.state) if pin.function == "output" else float(pin.state != (pin.pull == "up"))}
                for info, pin in sorted(Device.pin_factory.pins.items(), key=lambda item: item[0].name)]
        return {"title": os.path.basename(sys.argv[0]), "pins": pins, "strips": [[list(color)[:3] for color in strip] for strip in strips]}

    def hold(name, down):
        for info, pin in Device.pin_factory.pins.items():
            if info.name == name and pin.function == "input":
                pin.drive_low() if down == (pin.pull == "up") else pin.drive_high()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def reply(self, body, mime):
            self.send_response(200); self.send_header("Content-Type", mime); self.send_header("Cache-Control", "no-store"); self.end_headers()
            self.wfile.write(body.encode())
        def do_GET(self):
            if self.path == "/state":
                seen.set()
                return self.reply(json.dumps(state()), "application/json")
            self.reply(PAGE, "text/html; charset=utf-8")
        def do_POST(self):
            _, action, name = self.path.split("/")  # /press/GPIO27, /release/GPIO27
            hold(name, action == "press")
            self.reply("{}", "application/json")

    def pop_up():
        time.sleep(1.5)
        if not seen.is_set(): webbrowser.open(f"http://localhost:{PORT}")  # no tab from the last run: open one

    PAGE = """<!doctype html><meta charset=utf-8><title>simulator</title>
<style>
 *{box-sizing:border-box} body{font:16px system-ui;background:#1c1c1e;color:#ddd;text-align:center;user-select:none}
 #pins,.strip{display:flex;gap:2em;justify-content:center;flex-wrap:wrap;margin:2em}
 .lamp,.pixel{width:4em;height:4em;border-radius:50%;margin:0 auto .5em;border:2px solid #444}
 .pixel{width:1.6em;height:1.6em;margin:0} .strip{gap:.5em}
 button{font:inherit;width:6em;height:4em;margin-bottom:.5em;border-radius:1em;border:2px solid #888;background:#3a3a3c;color:#fff}
 button.down{background:#8c1ac4} small{color:#888} #gone{color:#e01b24}
</style>
<h1 id=title></h1><div id=pins></div><div id=strips></div><p id=gone hidden>not running</p>
<script>
 const post = (action, pin) => fetch("/" + action + "/" + pin, {method: "POST"});
 let drawn = "";
 function draw(s) {
   document.title = title.textContent = s.title + " simulator";
   const layout = JSON.stringify(s.pins.map(p => [p.pin, p.name, p.input]));
   if (layout != drawn) {  // rebuild only when a device appears, so a held button stays held
     drawn = layout;
     pins.innerHTML = s.pins.map(p => "<div>" + (p.input ? "<button data-pin=" + p.pin + ">hold</button>" : "<div class=lamp id=" + p.pin + "></div>")
       + "<div>" + p.name + "</div><small>" + p.pin + "</small></div>").join("");
     for (const b of pins.querySelectorAll("button")) {
       const set = down => { if (b.classList.contains("down") != down) { b.classList.toggle("down", down); post(down ? "press" : "release", b.dataset.pin); } };
       b.onpointerdown = () => set(true); b.onpointerup = b.onpointerleave = () => set(false);
     }
   }
   for (const p of s.pins) if (!p.input) document.getElementById(p.pin).style.background = "rgba(255,200,0," + p.on + ")";
   strips.innerHTML = s.strips.map(strip => "<div class=strip>" + strip.map(c => "<div class=pixel style='background:rgb(" + c + ")'></div>").join("") + "</div>").join("");
 }
 setInterval(() => fetch("/state").then(r => r.json()).then(s => { gone.hidden = true; draw(s); }).catch(() => gone.hidden = false), 100);
</script>"""

    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever, daemon=True).start()
    threading.Thread(target=pop_up, daemon=True).start()
