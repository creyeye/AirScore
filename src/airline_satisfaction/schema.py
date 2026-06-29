TARGET_COLUMN = "satisfaction"
POSITIVE_LABEL = "satisfied"
NEGATIVE_LABEL = "neutral or dissatisfied"

ID_COLUMNS = ["Unnamed: 0", "id"]

SERVICE_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

SERVICE_LABELS = {
    "Inflight wifi service": "Wi-Fi на борту",
    "Departure/Arrival time convenient": "Удобство времени вылета/прилета",
    "Ease of Online booking": "Удобство онлайн-бронирования",
    "Gate location": "Расположение выхода на посадку",
    "Food and drink": "Питание и напитки",
    "Online boarding": "Онлайн-посадка",
    "Seat comfort": "Комфорт кресла",
    "Inflight entertainment": "Развлечения на борту",
    "On-board service": "Сервис экипажа",
    "Leg room service": "Место для ног",
    "Baggage handling": "Обработка багажа",
    "Checkin service": "Регистрация на рейс",
    "Inflight service": "Общий сервис в полете",
    "Cleanliness": "Чистота",
}

LOW_RELIABILITY_SERVICE_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
]

NUMERIC_COLUMNS = [
    "Age",
    "Flight Distance",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
]

CATEGORICAL_COLUMNS = [
    "Gender",
    "Customer Type",
    "Type of Travel",
    "Class",
]

DERIVED_COLUMNS = [
    "Total_Delay",
    "Is_Delayed",
    "Avg_Service",
]

SCALED_COLUMNS = NUMERIC_COLUMNS + ["Total_Delay", "Avg_Service"]

ENCODED_CATEGORICAL_COLUMNS = [f"{column}_encoded" for column in CATEGORICAL_COLUMNS]

DEFAULT_FEATURE_COLUMNS = (
    SERVICE_COLUMNS
    + NUMERIC_COLUMNS
    + DERIVED_COLUMNS
    + ENCODED_CATEGORICAL_COLUMNS
)

REQUIRED_INPUT_COLUMNS = SERVICE_COLUMNS + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
