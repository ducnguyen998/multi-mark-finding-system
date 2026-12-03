from routes import (
    route_image_retriever,
    route_inferencer, 
    route_model_supplier
)

route_inf = route_inferencer.router
route_rtr = route_image_retriever.router
route_sup = route_model_supplier.router