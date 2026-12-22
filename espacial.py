"""Fay-Herriot espacial (efectos SAR sobre distritos vecinos) por REML, con predicción para distritos sin muestra.

y = Xβ + u + e,  u ~ N(0, σ²·C(ρ)),  C(ρ) = [(I-ρW)'(I-ρW)]⁻¹,  W = contigüidad estandarizada por filas.
C(ρ) se calcula sobre TODOS los distritos del mapa, así un distrito sin muestra toma información de sus vecinos.
"""
import geopandas as gpd, numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from fay_herriot import diseno

RHOS = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .85, .9, .95, .98])

def pesos(dist, orden):
    """Matriz W en el orden de UBIGEO dado; los distritos aislados se unen a su vecino más cercano."""
    g = dist.set_index("UBIGEO").loc[list(orden)].to_crs(32718); geo = g.geometry.make_valid(); m = len(g)
    b = gpd.GeoDataFrame(geometry=geo.buffer(200).values, crs=32718)      # 200 m: tolera huecos del contorno simplificado
    i, j = b.sindex.query(b.geometry, predicate="intersects"); W = np.zeros((m, m)); W[i, j] = 1; np.fill_diagonal(W, 0)
    aisl = np.where(W.sum(1) == 0)[0]; c = np.column_stack([geo.centroid.x, geo.centroid.y])
    for a in aisl:
        d = np.hypot(*(c - c[a]).T); d[a] = np.inf; k = d.argmin(); W[a, k] = W[k, a] = 1
    return W / W.sum(1, keepdims=True), len(aisl)

def covarianzas(W):
    I = np.eye(len(W)); out = []
    for r in RHOS:
        A = np.linalg.inv(I - r * W); out.append(A @ A.T)
    return np.stack(out)

def _reml(ls, C, D, X, y):
    V = np.exp(ls) * C; V[np.diag_indices_from(V)] += D
    c = cho_factor(V, lower=True, overwrite_a=True, check_finite=False)
    Z = cho_solve(c, np.column_stack([X, y]), check_finite=False); M = X.T @ Z[:, :-1]
    b = np.linalg.solve(M, X.T @ Z[:, -1]); q = (y - X @ b) @ (Z[:, -1] - Z[:, :-1] @ b)
    return np.log(np.diag(c[0])).sum() + np.log(np.diag(np.linalg.cholesky(M))).sum() + .5 * q

def ajustar_predecir(tr, cols, s, todos, Cs, y="p_dir", var="var_dir"):
    """tr: distritos con muestra; s: posición de cada uno en `todos`. Devuelve predicción y varianza para todos."""
    X, yy, D = diseno(tr, cols), tr[y].to_numpy(float), tr[var].to_numpy(float); mejor = None
    for k, r in enumerate(RHOS):
        o = minimize_scalar(_reml, bounds=(np.log(1e-5), np.log(.2)), args=(Cs[k][np.ix_(s, s)], D, X, yy), method="bounded", options={"xatol": .01})
        if mejor is None or o.fun < mejor[0]: mejor = (o.fun, k, np.exp(o.x))
        elif o.fun > mejor[0] + 10: break                                  # la verosimilitud ya cae con claridad
    f, k, s2 = mejor; Ct = s2 * Cs[k][:, s]; c = cho_factor(Ct[s] + np.diag(D), lower=True)
    ViX = cho_solve(c, X); Q = np.linalg.inv(X.T @ ViX); b = Q @ (ViX.T @ yy)
    Xt = diseno(todos, cols); pred = Xt @ b + Ct @ cho_solve(c, yy - X @ b)
    R = Xt - Ct @ ViX
    varp = s2 * np.diag(Cs[k]) - (Ct * cho_solve(c, Ct.T).T).sum(1) + ((R @ Q) * R).sum(1)
    return pred, varp, {"rho": RHOS[k], "sigma2": s2, "menos_loglik_reml": f}
