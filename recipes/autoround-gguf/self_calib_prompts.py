"""Prompt pool for the self-generated calibration conversations (gen_self_calib.py).

build_prompt_pool(450)[:400] gives the 400 prompts used for every model in BENCHMARKS.md: tool calls
(weather, documentation search, arithmetic, calendar) and short plain explanations.
"""
TOOLS_CATALOG = [
    {
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get current weather and forecast for a city.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {'type': 'string'},
                    'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']},
                },
                'required': ['city'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'search_docs',
            'description': 'Search technical documentation by query and max results.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string'},
                    'limit': {'type': 'integer'},
                },
                'required': ['query'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'calculate_metric',
            'description': 'Evaluate a numeric expression or unit conversion.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'expression': {'type': 'string'},
                    'precision': {'type': 'integer'},
                },
                'required': ['expression'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'schedule_event',
            'description': 'Create a calendar event with title, date, and duration_minutes.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'title': {'type': 'string'},
                    'date': {'type': 'string'},
                    'duration_minutes': {'type': 'integer'},
                },
                'required': ['title', 'date'],
            },
        },
    },
]

CITIES = ['Tokyo', 'Osaka', 'San Francisco', 'London', 'Berlin', 'Seoul', 'Toronto', 'Sydney', 'Paris', 'Singapore',
          'Seattle', 'Boston', 'Munich', 'Zurich', 'Kyoto', 'Austin', 'Chicago', 'Amsterdam', 'Dublin', 'Taipei']
TOPICS = ['SMMU page tables', 'KV cache quantization', 'FlashAttention tiling', 'DMA buffer alignment', 'CUDA graphs',
          'rope scaling', 'tokenization', 'matrix multiplication', 'memory bandwidth', 'speculative decoding',
          'pipeline parallelism', 'gradient checkpointing', 'layer normalization', 'rotary embeddings', 'weight packing']
EXPRS = ['(128 * 4096) / 1024', '2048 * 0.75 + 16', '36 * 1024 - 12464', '512 * 262144 * 4 / (1024*1024)',
         '1024 / 8 + 64 * 3', '42 * 17 - 89', '19.5 * 3.2 + 7.1', '8192 / 128 * 5', '99 * 101 + 1', '16384 * 2 / 512']
EVENTS = ['Design Review', 'Kernel Sync', 'Benchmark Triage', 'Release Check', 'Architecture Deep Dive',
          'Weekly Standup', 'Perf Audit', 'QA Signoff', 'Planning Session', 'Code Walkthrough']
DATES = ['2026-12-08', '2026-12-09', '2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15']


def build_prompt_pool(total=450):
    prompts = []
    for i in range(total):
        kind = i % 5
        if kind == 0:
            city = CITIES[i % len(CITIES)]
            unit = 'celsius' if i % 2 == 0 else 'fahrenheit'
            msg = f'Check the current weather in {city} in {unit}. Use the appropriate tool.'
            tools = [TOOLS_CATALOG[0], TOOLS_CATALOG[1]]
        elif kind == 1:
            topic = TOPICS[i % len(TOPICS)]
            lim = (i % 5) + 3
            msg = f'Find up to {lim} technical notes about {topic} using the documentation search tool.'
            tools = [TOOLS_CATALOG[1], TOOLS_CATALOG[2]]
        elif kind == 2:
            expr = EXPRS[i % len(EXPRS)]
            msg = f'Compute {expr} with 2 decimal places of precision.'
            tools = [TOOLS_CATALOG[2], TOOLS_CATALOG[0]]
        elif kind == 3:
            ev = EVENTS[i % len(EVENTS)]
            dt = DATES[i % len(DATES)]
            dur = 30 + (i % 3) * 15
            msg = f'Schedule "{ev}" on {dt} for {dur} minutes.'
            tools = [TOOLS_CATALOG[3], TOOLS_CATALOG[1]]
        else:
            topic = TOPICS[i % len(TOPICS)]
            msg = f'Explain {topic} concisely in 3 bullet points, focusing on practical memory and latency trade-offs.'
            tools = None
        prompts.append((msg, tools))
    return prompts


