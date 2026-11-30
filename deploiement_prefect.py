from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

# Sans fuseau explicite, Prefect utilise l'UTC (1 h de decalage avec Tunis)
TZ = "Africa/Tunis"


if __name__ == "__main__":
    # Pipeline complet : tous les jours a 02h00
    all_deployment = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedules=[Cron("0 2 * * *", timezone=TZ)],
        tags=["full-pipeline", "mlops"],
    )

    # Reentrainement : chaque lundi a 03h00
    train_deployment = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedules=[Cron("0 3 * * 1", timezone=TZ)],
        tags=["training", "mlops"],
    )

    # Predictions : toutes les heures
    predict_deployment = predict_flow.to_deployment(
        name="ml-pipeline-predict",
        schedules=[Cron("0 * * * *", timezone=TZ)],
        tags=["prediction", "mlops"],
    )

    # Sans planification : lances a la main (bouton Run ou CLI)
    evaluate_deployment = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
    )
    install_deployment = install_flow.to_deployment(
        name="ml-pipeline-install", tags=["setup", "mlops"]
    )
    clean_deployment = clean_flow.to_deployment(
        name="ml-pipeline-clean", tags=["maintenance", "mlops"]
    )
    code_deployment = code_flow.to_deployment(
        name="ml-pipeline-code", tags=["code", "mlops"]
    )

    serve(
        all_deployment,
        train_deployment,
        predict_deployment,
        evaluate_deployment,
        install_deployment,
        clean_deployment,
        code_deployment,
    )
