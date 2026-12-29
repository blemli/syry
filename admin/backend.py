#!/usr/bin/env python3
"""syry settings in the browser (http://syry.local): edits the schema.json fields of config.json.
other keys in that file (the phone's login, ...) are never sent to the browser and never overwritten.
on the settings hotspot (hotspot.py) every dns name resolves to the pi, so the phones' connectivity probes land here: until
the phone has saved once they get a redirect to this page (-> the phone shows it as a captive portal), afterwards the answer
a working internet would give, so the captive window closes with "connected"."""
import ipaddress, os, re, socket, sys, time
import click, flask
from icecream import ic

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import SCHEMA, config, remember
import loudspeaker, phone, phonebook, recordings, teacher

app = flask.Flask(__name__)
app.json.sort_keys = False  # keep the field order of the schema
FIELDS = list(SCHEMA["properties"])
HOTSPOT_NET = ipaddress.ip_network("10.42.0.0/24")
HOTSPOT_URL = "http://10.42.0.1/"
HOTSPOT_PROBE = ipaddress.ip_address("192.0.2.1")  # hotspot.PROBE_ADDRESS: one of the pi's own addresses while the hotspot is open
HOTSPOT_SESSION = os.path.expanduser("~/.cache/syry/hotspot_until")  # written by hotspot.open(): a save before that does not count
signed_in = {}  # hotspot client -> time of its last save
TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "array": list, "object": dict}


def hotspot_client():
    try: return ipaddress.ip_address(flask.request.remote_addr or "") in HOTSPOT_NET
    except ValueError: return False


def probe_answer():
    """what the connectivity checks of android / ios+macos / windows / firefox expect when the internet works"""
    host, path = flask.request.host.lower(), flask.request.path.lower()
    if "apple" in host or path.endswith(("hotspot-detect.html", "success.html")):
        answer = flask.Response("<HTML><HEAD><TITLE>Success</TITLE></HEAD><BODY>Success</BODY></HTML>", mimetype="text/html")
    elif path.endswith("connecttest.txt"): answer = flask.Response("Microsoft Connect Test", mimetype="text/plain")
    elif path.endswith("ncsi.txt"): answer = flask.Response("Microsoft NCSI", mimetype="text/plain")
    elif path.endswith("success.txt"): answer = flask.Response("success", mimetype="text/plain")
    else: answer = flask.Response("", status=204)  # android (generate_204) and everything else
    answer.headers["Cache-Control"] = "no-store"
    return answer


@app.before_request
def only_local_hosts():
    """no login (lan device), but refuse foreign Host headers: a web page elsewhere cannot reach us through dns rebinding"""
    host = flask.request.host.lower()
    host = host[1:host.index("]")] if host.startswith("[") else host.split(":")[0]
    me = socket.gethostname().lower()
    if host in ("localhost", me, me + ".local"): return
    try:
        if ipaddress.ip_address(host).is_private or ipaddress.ip_address(host) == HOTSPOT_PROBE: return
    except ValueError: pass
    if hotspot_client():  # a phone on the settings hotspot asking for any other name: its connectivity probe
        try: done = signed_in.get(flask.request.remote_addr, 0) > os.path.getmtime(HOTSPOT_SESSION)
        except OSError: done = False
        if done: return probe_answer()
        answer = flask.redirect(HOTSPOT_URL, code=302)
        answer.headers["Cache-Control"] = "no-store"
        return answer
    return "unknown host", 421


def fits(value, field):
    """the browser checks the schema too, but it is not the only one who can post"""
    if not isinstance(value, TYPES[field["type"]]) or isinstance(value, bool) != (field["type"] == "boolean"): return False
    if field["type"] == "string": return len(value) <= field.get("maxLength", 500) and value in field.get("enum", [value]) and bool(re.fullmatch(field.get("pattern", ".*"), value))
    if field["type"] == "number": return field.get("minimum", value) <= value <= field.get("maximum", value)
    if field["type"] == "array": return field.get("minItems", 0) <= len(value) <= field.get("maxItems", 500) and all(fits(item, field["items"]) for item in value)
    if field["type"] == "object": return set(value) <= set(field["properties"]) and all(fits(v, field["properties"][k]) for k, v in value.items())
    return True


@app.route("/")
def edit():
    return app.send_static_file("edit.html")


@app.route("/schema.json")
def schema():
    return flask.jsonify(SCHEMA)


@app.route("/config/get")
def config_get():
    return flask.jsonify({**{key: config()[key] for key in FIELDS}, "loudspeaker": loudspeaker.is_on()})  # yesterday's is off


@app.route("/config/set", methods=["POST"])
def config_set():
    new = flask.request.get_json(silent=True)
    if not isinstance(new, dict): return "json object expected", 400
    wrong = [key for key in FIELDS if key in new and not fits(new[key], SCHEMA["properties"][key])]
    if wrong: return "does not fit: " + ", ".join(wrong), 400
    before, old = config()["phone"], config()
    ic("settings saved", [key for key in FIELDS if key in new and new[key] != old[key]], hotspot_client())
    remember(**{key: new[key] for key in FIELDS if key in new})  # only the editable fields
    if "loudspeaker" in new and new["loudspeaker"] != loudspeaker.is_on(): loudspeaker.switch(new["loudspeaker"])  # until midnight
    if hotspot_client():
        signed_in[flask.request.remote_addr] = time.time()  # from now on this phone's probes say "online"
        if config()["phone"] != before: trust_new_phone()
    return flask.jsonify(saved=True)


def trust_new_phone():
    """another telephone, entered by somebody who stands at the box (the settings wifi needs the button and the sticker):
    remember its certificate. from the lan a new address only works if it is still the same telephone"""
    try: phone.trust()
    except Exception: remember(phone_fingerprint="")


@app.route("/people")
def people():
    """for the teacher: who is in kurt's phonebook (the copy the box fetched last)"""
    return flask.jsonify(sorted(contact.name for contact in phonebook.parse(phonebook.cached())))


@app.route("/teach", methods=["GET", "POST"])
def teach():
    """POST {"name": ...}: the next press on the box teaches that name. GET: how far it is"""
    if flask.request.method == "POST":
        name = (flask.request.get_json(silent=True) or {}).get("name")
        if name not in [contact.name for contact in phonebook.parse(phonebook.cached())]: return "nobody like that", 400
        teacher.ask(name)
        ic("teach me", name)
    return flask.jsonify({**teacher.asked(), "waiting": teacher.is_waiting()})


@app.route("/recordings")
def recordings_list():
    """the last 5 things said into the box"""
    return flask.jsonify(recordings.kept())


@app.route("/recordings/<name>")
def recording(name):
    if not re.fullmatch(r"\d+\.wav", name): return "no such recording", 404
    answer = flask.send_from_directory(recordings.FOLDER, name, mimetype="audio/wav")
    answer.headers["Cache-Control"] = "no-store"
    return answer


@click.command(help=__doc__)
@click.option("--port", default=8080, show_default=True)
def main(port):
    import waitress
    waitress.serve(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
