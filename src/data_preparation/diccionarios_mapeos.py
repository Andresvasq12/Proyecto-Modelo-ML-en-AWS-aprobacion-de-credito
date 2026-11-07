mapa_grado = {
    'tecnologico': 'tecnologico',
    'tecnico': 'tecnico',

    'primaria': 'primaria',
    'secundaria': 'secundaria',
    'bachillerato': 'bachillerato',
    'ninguno': 'otra',

    'universitario': 'universitario',
    'universidad': 'universidad',

    'especializacion': 'postgrado',
    'postgrado': 'postgrado',
    'maestria': 'postgrado',
    'doctorado': 'postgrado'
}

mapa_civil = {
    'casado': 'CASADO_O_UNION',
    'union libre': 'CASADO_O_UNION',
    'divorciado': 'DIVORCIADO',
    'viudo': 'VIUDO',
    'soltero': 'SOLTERO'
}

mapa_vivienda = {
    'arrendada': 'ARRENDADA',
    'propia sin hipoteca': 'PROPIA_SIN_HIPOTECA',
    'propia': 'PROPIA_SIN_HIPOTECA',
    'propia con hipoteca': 'PROPIA_CON_HIPOTECA',
    'sin patrimonio': 'OTRA',
    'familiar': 'OTRA'
}

mapa_habito = {
    'b': 'B',
    'e': 'E',
    'c': 'C',
    'a': 'HABITO_BAJA_FREC',
    'k': 'HABITO_BAJA_FREC',
    'd': 'HABITO_BAJA_FREC'
}

mapa_riesgo = {
    'a': 'R_EXCELENTE', 'aa': 'R_EXCELENTE',
    'b': 'R_MEDIO', 'bb': 'R_MEDIO', 'c': 'R_MEDIO', 'cc': 'R_MEDIO',
    'd': 'R_CRITICO', 'e': 'R_CRITICO', 'k': 'R_CRITICO',
    '-': 'R_EXCELENTE'   # ruido imputado a la categoría mayoritaria
}

mapa_marcas = {'marca a': 'MARCA_PRINCIPAL'} 

mapa_perfil = {
    'empleado': 'EMPLEADO',
    'independiente sin establecimiento': 'INDEP_SIN_EST',
    'independiente con establecimiento': 'INDEP_CON_EST'
}

mapa_contrato = {
    'indefinido': 'ESTABLE',
    'carrera administrati': 'ESTABLE',
    'libre nombramiento': 'ESTABLE',
    'provisionalidad': 'ESTABLE',
    'termino fijo': 'ESTABLE',

    'por obra o labor': 'TEMPORAL',
    'temporal': 'TEMPORAL',

    'independiente sin establecimiento': 'INDEPENDIENTE',
    'independiente con establecimiento': 'INDEPENDIENTE',

    'otra': 'otra',}
 