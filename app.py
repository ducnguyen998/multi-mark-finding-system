import sys

from pathlib import (
    Path
)

sys.path.append(str(Path(__file__).parent))

from fastapi import (
    FastAPI
)
from middleware import (
    LogMiddleware,
    setup_cors
)
from routes.base import (
    route_inf, 
    route_rtr,
    route_sup
)

app = FastAPI()
app.add_middleware(LogMiddleware)
setup_cors(app)
app.include_router(router=route_inf)
app.include_router(router=route_rtr)
app.include_router(router=route_sup)

