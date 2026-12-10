"""Focused queries for reviewing a TFG and synthesizing its literature."""

from research_rag.backends.anythingllm import AnythingLLMBackend
from research_rag.local import LocalResearch

REVIEW_QUESTIONS = (
    (
        "Trabajo realizado",
        "Resume en español el trabajo que consta como realizado en el TFG. "
        "Busca decisiones metodológicas, código implementado y resultados registrados. "
        "Distingue los planes de los pasos ya ejecutados y las pruebas sintéticas "
        "del piloto de los resultados del TFG. Si solo constan planes, usa kind plan y "
        "expresa cada uno como objetivo o actividad pendiente. Una lista en infinitivo "
        "o un objetivo del TFG nunca acreditan que se haya implementado o evaluado.",
    ),
    (
        "Decisiones y evidencia pendiente",
        "Revisa en español la justificación de las decisiones metodológicas del TFG "
        "y la evidencia que respalda sus resultados. Busca limitaciones explícitas, "
        "experimentos pendientes y decisiones cuyo razonamiento aún esté en discusión. "
        "Identifica lagunas concretas en "
        "los fragmentos consultados, sin asumir que una actividad no se hizo solo "
        "porque no aparece documentada en ellos.",
    ),
    (
        "Próximos pasos",
        "Propón en español hasta tres próximos pasos para el TFG, en orden de prioridad. "
        "Para cada uno explica qué evidencia del proyecto lo motiva, qué habría que "
        "hacer y cómo comprobar el resultado. Usa kind proposal en cada paso. "
        "Prioriza una acción específica que se pueda validar con los datos del proyecto.",
    ),
)

LITERATURE_QUESTION = (
    "Prepara en español una matriz de evidencia bibliográfica en Markdown para el TFG. "
    "Usa exclusivamente los artículos de Zotero recuperados para esta matriz. "
    "Incluye una fila por artículo con fuente, cobertura, método, hallazgo, limitación "
    "y fragmento que respalda lo indicado. Marca la información que no consta en el "
    "material recuperado. Si no se recuperaron artículos, indícalo expresamente."
)


def review_project(backend: AnythingLLMBackend | LocalResearch, workspace: str) -> list[dict]:
    """Run focused queries separately so each topic can retrieve its own evidence."""
    if isinstance(backend, LocalResearch):
        searches = (
            "TFG experimentos realizados resultados implementación estado trabajo metodología",
            "TFG limitaciones evaluación validación pendiente decisiones experimentos",
            "TFG hipótesis experimentos siguientes pasos evaluación pendiente protocolo",
        )
        sections = []
        for (section, question), search in zip(REVIEW_QUESTIONS, searches, strict=True):
            result = backend.ask(
                workspace, question, retrieval_query=search, source_type=("notes", "code"),
                required_kind="proposal" if section == "Próximos pasos" else None,
                progress_review=section == "Trabajo realizado",
            )
            sections.append({"section": section, **result})
        return sections
    return [
        {"section": section, **backend.ask(workspace, question)}
        for section, question in REVIEW_QUESTIONS
    ]
