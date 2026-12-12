# Un modelo por rezago, con la misma ventana de días en todos los ajustes.
args <- commandArgs(trailingOnly = TRUE)
datos <- read.csv(args[[1]])
rezagos <- as.integer(strsplit(args[[2]], ",", fixed = TRUE)[[1]])
gl_tiempo <- as.integer(args[[3]])

filas <- seq.int(max(rezagos) + 1L, nrow(datos))
ventana <- datos[filas, ]

ajustar <- function(rezago) {
    ventana$pm_previa <- datos$pm25[filas - rezago]
    modelo <- glm(
        consultas ~ pm_previa + temperatura + humedad + factor(dia_semana) +
            splines::ns(dia, df = gl_tiempo),
        family = quasipoisson(link = "log"),
        data = ventana
    )
    efecto <- coef(summary(modelo))["pm_previa", ]
    data.frame(
        rezago = rezago,
        dias_analizados = nrow(ventana),
        beta = efecto[["Estimate"]],
        error_estandar = efecto[["Std. Error"]]
    )
}

write.csv(do.call(rbind, lapply(rezagos, ajustar)), args[[4]], row.names = FALSE)
