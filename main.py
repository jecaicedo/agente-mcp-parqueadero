from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import httpx
import re
import unicodedata

try:
	import google.generativeai as genai
except Exception:
	genai = None

# Cargar variables de entorno desde .env si existe
try:
	from dotenv import load_dotenv
	load_dotenv()
except Exception:
	pass

AGENT_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
BACK_BASE_URL = os.getenv("BACK_BASE_URL", "http://localhost:8000")

app = FastAPI(title="Agent MCP - Reportes")

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


class ChatMessage(BaseModel):
	message: str


class ChatResponse(BaseModel):
	reply: str


# Memoria simple para continuar flujos (no apto para multiusuario concurrente)
PENDING_CREATE: dict = {"plate": None}


def _strip_accents(s: str) -> str:
	try:
		return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
	except Exception:
		return s

def _fmt_pct(v: float | None) -> str:
	if v is None:
		return "N/A"
	try:
		return f"{v*100:.0f}%"
	except Exception:
		return "N/A"


def _fmt_cop(v: int | float | None) -> str:
	if v is None:
		return "N/A"
	try:
		return f"$ {int(v):,}".replace(",", ".")
	except Exception:
		return "N/A"


async def _fetch_occupancy_json() -> dict:
	async with httpx.AsyncClient(timeout=30) as client:
		r = await client.get(f"{BACK_BASE_URL}/reports/occupancy")
		r.raise_for_status()
		return r.json()


async def _list_parking_lots() -> list[dict]:
	async with httpx.AsyncClient(timeout=30) as client:
		r = await client.get(f"{BACK_BASE_URL}/reports/parking-lots")
		r.raise_for_status()
		return r.json() or []


def _extract_plate(text: str) -> str | None:
	# Patrón típico Colombia ABC123; permitir variantes con guion
	m = re.search(r"\b([A-Z]{3}[- ]?\d{3})\b", text.upper())
	return m.group(1).replace(" ", "").replace("-", "") if m else None


def _extract_parking_hint(text: str) -> str | None:
	t = text.lower()
	# permitir nombres con espacios y artículos: "al/el/la/del/de" y errores comunes
	patterns = [
		# parqueadero Centro / parqueadero del Centro / al parqueadero Centro
		r"(?:al\s+)?parqu[eé]adero\s+(?:del\s+|de\s+|la\s+|el\s+)?([a-záéíóúñ0-9][a-záéíóúñ0-9\s]{0,40})",
		# en Centro / al Centro
		r"\b(?:en|al|del|de)\s+([a-záéíóúñ0-9][a-záéíóúñ0-9\s]{0,40})",
	]
	for pat in patterns:
		m = re.search(pat, t)
		if m:
			name = m.group(1).strip()
			# limpiar palabras de relleno comunes al final
			name = re.sub(r"\s+(?:por|para|a)$", "", name).strip()
			return name if name else None
	return None


async def _resolve_parking_id(hint: str | None) -> int | None:
	if not hint:
		return None
	lots = await _list_parking_lots()
	hint_norm = _strip_accents(hint.strip().lower())
	# match por exacto, empieza con o contiene
	for it in lots:
		name_raw = str(it.get("name", "")).strip()
		name = _strip_accents(name_raw.lower())
		if name == hint_norm or name.startswith(hint_norm) or hint_norm in name:
			return int(it.get("id"))
	return None


async def call_backend_for_intent(intent: str, query: str) -> str:
	async with httpx.AsyncClient(timeout=30) as client:
		try:
			if intent == "occupancy":
				r = await client.get(f"{BACK_BASE_URL}/reports/occupancy")
				r.raise_for_status()
				data = r.json()
				g = (data or {}).get("global", {})
				avg = _fmt_pct(g.get("avg_occupancy"))
				peak = _fmt_pct(g.get("peak"))
				return f"Ocupación promedio: {avg} · Pico: {peak}"
			if intent == "finance":
				r = await client.get(f"{BACK_BASE_URL}/finance/reports")
				r.raise_for_status()
				data = r.json()
				tot = (data or {}).get("totals", {})
				rev = _fmt_cop(tot.get("revenue"))
				avg = _fmt_cop(tot.get("avg_daily"))
				best = (tot or {}).get("best_day", {})
				best_str = f"{best.get('date','N/A')} ({_fmt_cop(best.get('revenue'))})"
				return f"Ingresos totales: {rev} · Promedio diario: {avg} · Mejor día: {best_str}"
			if intent == "export_pdf":
				r = await client.get(f"{BACK_BASE_URL}/export/pdf")
				r.raise_for_status()
				job = r.json()
				return f"{job.get('message','Exportación PDF iniciada')} (id: {job.get('job_id','-')})"
			if intent == "export_excel":
				r = await client.get(f"{BACK_BASE_URL}/export/excel")
				r.raise_for_status()
				job = r.json()
				return f"{job.get('message','Exportación Excel iniciada')} (id: {job.get('job_id','-')})"
			if intent == "forecast":
				# Pronóstico simple basado en promedio global y tendencia de horas
				data = await _fetch_occupancy_json()
				g = (data or {}).get("global", {})
				by_hour = (data or {}).get("by_hour", [])
				avg_val = g.get("avg_occupancy") or 0.65
				peak_val = g.get("peak") or 0.85
				boost = 0.08 if peak_val >= 0.8 else 0.04
				est = min(0.95, max(0.3, avg_val + boost))
				ref_hour = None
				if by_hour:
					ref = max(by_hour, key=lambda x: x.get("avg", 0))
					ref_hour = f"Tendencia de pico alrededor de {ref.get('hour')}"
				est_str = _fmt_pct(est)
				base_str = _fmt_pct(avg_val)
				ref_str = f". {ref_hour}" if ref_hour else ""
				return (
					f"En ~2 horas, estimo una ocupación cercana a {est_str} (±5%). "
					f"Base actual: {base_str}{ref_str}."
				)
			if intent == "advice":
				# Consejos operativos simples; si piden sobre finanzas, enfocar a ingresos/costos
				lower = (query or "").lower()
				finance_focus = any(w in lower for w in ["finanza", "ingreso", "recaudo", "venta", "utilidad", "costos", "gasto", "rentabilidad"])
				data = await _fetch_occupancy_json()
				g = (data or {}).get("global", {})
				avg_val = g.get("avg_occupancy") or 0.65
				peak_val = g.get("peak") or 0.85
				if finance_focus:
					return (
						"Tres acciones para mejorar finanzas desde operación: \n"
						f"- Tarifa dinámica en picos (pico: {_fmt_pct(peak_val)}) para capturar mayor disposición a pagar.\n"
						"- Descuentos fuera de pico para elevar ocupación base (aprovecha capacidad ociosa).\n"
						"- Paquetes/membresías para clientes frecuentes que estabilicen ingresos."
					)
				return (
					"Algunos consejos para optimizar el flujo: \n"
					f"- Ajusta el personal en horas pico (pico: {_fmt_pct(peak_val)}).\n"
					f"- Señaliza accesos alternos cuando superes {_fmt_pct(0.8)}.\n"
					f"- Considera tarifas dinámicas si el promedio supera {_fmt_pct(0.7)} (actual: {_fmt_pct(avg_val)})."
				)
			if intent == "last_entry":
				# Si el usuario especifica parqueadero, filtramos
				p_hint = _extract_parking_hint(query)
				params = {}
				p_name = None
				if p_hint:
					p_id = await _resolve_parking_id(p_hint)
					if p_id:
						params["parking_lot_id"] = p_id
						try:
							for it in await _list_parking_lots():
								if int(it.get("id")) == int(p_id):
									p_name = str(it.get("name", "")).strip() or None
									break
						except Exception:
							pass
				r = await client.get(f"{BACK_BASE_URL}/reports/last-entry", params=params)
				r.raise_for_status()
				data = r.json() or {}
				plate = data.get("vehicle_plate") or "N/A"
				when = data.get("entry_time") or "desconocida"
				where_str = f" en parqueadero {p_name}" if p_name else ""
				return f"La última placa registrada{where_str} es {plate} (entrada: {when})."
			if intent == "create_session":
				plate = _extract_plate(query) or ""
				p_hint = _extract_parking_hint(query)
				p_id = await _resolve_parking_id(p_hint) if p_hint else None
				if not plate:
					return "Necesito la placa (ej: ABC123) para crear la sesión."
				# Requerir explícitamente el parqueadero por nombre; si no viene, guardar placa y pedirlo
				p_name = None
				if not p_id:
					PENDING_CREATE["plate"] = plate
					return "Indícame el parqueadero (por nombre) para crear la sesión."
				else:
					# Intentar recuperar el nombre a partir de la lista
					try:
						for it in await _list_parking_lots():
							if int(it.get("id")) == int(p_id):
								p_name = str(it.get("name", "")).strip() or None
								break
					except Exception:
						pass
				payload = {"parking_lot_id": p_id, "vehicle_plate": plate}
				r = await client.post(f"{BACK_BASE_URL}/reports/session", json=payload)
				r.raise_for_status()
				data = r.json() or {}
				if not data.get("ok"):
					return "No fue posible crear la sesión. Verifica los datos."
				# Respuesta sin incluir el ID
				where_str = f" en parqueadero {p_name}" if p_name else ""
				return f"Vehículo con placa {plate} registrado correctamente{where_str}."
			if intent == "provide_parking":
				# Continuación del flujo: ya tenemos placa pendiente, ahora llega el parqueadero
				plate = PENDING_CREATE.get("plate") or ""
				if not plate:
					return "Primero indícame la placa (ej: ABC123) para crear la sesión."
				p_hint = _extract_parking_hint(query) or (query or "").strip().lower()
				p_id = await _resolve_parking_id(p_hint) if p_hint else None
				if not p_id:
					return "No identifiqué ese parqueadero. Dime el nombre tal como aparece en la lista."
				# intentar nombre legible
				p_name = None
				try:
					for it in await _list_parking_lots():
						if int(it.get("id")) == int(p_id):
							p_name = str(it.get("name", "")).strip() or None
							break
				except Exception:
					pass
				payload = {"parking_lot_id": p_id, "vehicle_plate": plate}
				r = await client.post(f"{BACK_BASE_URL}/reports/session", json=payload)
				r.raise_for_status()
				data = r.json() or {}
				# limpiar estado pase lo que pase
				PENDING_CREATE["plate"] = None
				if not data.get("ok"):
					return "No fue posible crear la sesión. Verifica los datos."
				where_str = f" en parqueadero {p_name}" if p_name else ""
				return f"Vehículo con placa {plate} registrado correctamente{where_str}."
		except httpx.HTTPError as e:
			return f"Error consultando backend: {str(e)}"
	return "No se encontró una acción para tu consulta"


def simple_intent_router(user_text: str) -> str:
	t = user_text.lower()
	def has_any(words: list[str]) -> bool:
		return any(w in t for w in words)
	# Saludos
	if has_any(["adios", "adiós", "hasta luego", "nos vemos", "chao", "bye", "gracias", "muchas gracias"]):
		return "farewell"
	if has_any(["hola", "buenas", "buenos días", "buenos dias", "buenas tardes", "buenas noches", "hey", "qué tal", "que tal"]):
		return "greeting"
	# Crear sesión (registrar placa)
	if has_any(["crea", "crear", "registra", "registrar", "agrega", "agregar", "ingresa", "ingresar", "ingresando"]) and has_any(["placa", "vehiculo", "vehículo", "auto", "carro", "sesion", "sesión"]):
		return "create_session"
	# Continuación: usuario aporta parqueadero
	if PENDING_CREATE.get("plate") and has_any(["parqueadero", "parquedero", "en ", "al "]) or (PENDING_CREATE.get("plate") and len(t.split()) <= 4):
		return "provide_parking"
	# Priorizar consejos si coexiste con finanzas
	if has_any(["consejo", "recomienda", "tips", "mejorar", "sugerencia", "cómo puedo mejorar", "como puedo mejorar"]):
		return "advice"
	# Última placa
	# Último vehículo que ingresó (priorizar sobre ocupación cuando coexista "parqueadero")
	if (
		has_any(["ultimo", "último"]) and has_any(["ingreso", "ingresó", "entro", "entró"]) and has_any(["parqueadero", "parquedero", " en ", " al ", " del ", " de "])
	) or has_any(["ultima placa", "última placa", "ultimo vehiculo", "último vehiculo", "ultimo vehículo", "último vehículo", "último vehiculo que ingresó", "ultimo vehiculo que ingreso", "último vehículo que ingresó", "último vehículo que ingreso"]):
		return "last_entry"
	# Ocupación: evitar colisión con consultas de "último vehículo" que contengan parqueadero
	if has_any(["ocupación", "ocupacion", "ocupancy"]) and not (has_any(["ultimo", "último"]) and has_any(["ingreso", "ingresó", "entro", "entró"])):
		return "occupancy"
	if has_any(["finanzas", "financiero", "financieros", "ingresos", "finance", "reporte financiero", "finanzas actuales", "reporte de finanzas"]):
		return "finance"
	if has_any(["pdf"]):
		return "export_pdf"
	if has_any(["excel"]):
		return "export_excel"
	if has_any(["pronóstico", "pronostico", "predec", "estimación", "estimacion", "en dos horas", "2 horas", "dos horas"]):
		return "forecast"
	return "general"


async def call_gemini(user_text: str, backend_hint: str | None = None) -> str:
	# Respuesta directa para saludos
	if backend_hint == "greeting":
		return "¡Hola! Soy tu asistente de reportes. Puedo ayudarte con ocupación, finanzas y más. ¿Qué necesitas hoy?"
	if backend_hint == "farewell":
		return "¡Gracias a ti! Si necesitas algo más, aquí estaré. ¡Hasta luego!"
	if GEMINI_API_KEY and genai is not None:
		try:
			genai.configure(api_key=GEMINI_API_KEY)
			model = genai.GenerativeModel(AGENT_MODEL)
			context_json = ""
			if backend_hint in ("occupancy", "finance", "forecast"):
				try:
					occ = await _fetch_occupancy_json()
					context_json = f"\nContexto (ocupación): {occ}\n"
				except Exception:
					pass
			style = (
				"Responde en español natural, cálido y conciso. Usa lenguaje humano, evita jerga técnica. "
				"Cuando estimes, da rangos (±5%) y explica brevemente en qué te basas. "
				"Si piden consejos, ofrece 2-3 acciones prácticas. "
			)
			prompt = (
				"Eres un asistente para reportes de parqueaderos. "
				"Puedes apoyarte en endpoints del backend: /reports/occupancy, /finance/reports, /export/pdf, /export/excel. "
				+ style + context_json + f"\nUsuario: {user_text}"
			)
			result = await model.generate_content_async(prompt)
			text = getattr(result, 'text', None) or (result.candidates[0].content.parts[0].text if getattr(result, 'candidates', None) else "")
			if backend_hint and backend_hint != "general":
				details = await call_backend_for_intent(backend_hint, user_text)
				return f"{text}\n\n{details}".strip()
			return text or "¿En qué te puedo ayudar hoy? Puedo ver ocupación, finanzas o preparar exportes."
		except Exception:
			pass
	# Fallbacks locales naturales
	if backend_hint == "greeting":
		return "¡Hola! Encantado de ayudarte. ¿Buscas ocupación, finanzas o un consejo rápido?"
	if backend_hint == "forecast":
		try:
			data = await _fetch_occupancy_json()
			g = (data or {}).get("global", {})
			avg = g.get("avg_occupancy") or 0.65
			est = min(0.95, max(0.3, avg + (0.08 if (g.get("peak") or 0.8) >= 0.8 else 0.04)))
			return (
				f"Si miramos la tendencia, en ~2 horas esperaría algo cerca de {_fmt_pct(est)} (±5%). "
				f"Ahora estamos alrededor de {_fmt_pct(avg)}; si no hay eventos inusuales, debería mantenerse en ese rango."
			)
		except Exception:
			return "En ~2 horas debería mantenerse en torno al 70–80%, salvo picos imprevistos."
	if backend_hint == "advice":
		return (
			"Te dejo 3 ideas rápidas: \n"
			"- Refuerza accesos en horas pico para reducir cuellos de botella.\n"
			"- Usa señalización dinámica cuando pases del 80% para guiar a espacios libres.\n"
			"- Considera promociones fuera de pico para aplanar la demanda."
		)
	if backend_hint and backend_hint != "general":
		details = await call_backend_for_intent(backend_hint, user_text)
		return details
	return (
		"¡Hola! Estoy aquí para ayudarte con ocupación, finanzas y exportes. "
		"Puedes decirme, por ejemplo: ‘estado de ocupación’, ‘finanzas del mes’ o ‘un consejo’."
	)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatMessage):
	if not req.message or not req.message.strip():
		raise HTTPException(status_code=400, detail="Mensaje vacío")

	intent = simple_intent_router(req.message)
	reply = await call_gemini(req.message, intent)
	return ChatResponse(reply=reply)


@app.get("/health")
async def health():
	return {"status": "ok", "model": AGENT_MODEL, "gemini": bool(GEMINI_API_KEY)}
