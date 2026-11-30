import argparse
from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load_data", action="store_true", help="Load the data")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict", action="store_true", help="Predict")
    parser.add_argument("--save", action="store_true", help="save the model")
    parser.add_argument("--load", action="store_true", help="load the model")
    parser.add_argument("--all", action="store_true", help="Run all the functions")
    args = parser.parse_args()

    if args.all:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        print("Data prepared.")
        model = train_model(x_train, y_train)
        save_model(model)
        model = load_model()
        evaluate_model(model, x_test, y_test)
        predictions = predict(x_test)
        print("First 10 predictions:", predictions[:10])
        print("All functions executed.")
        return

    if args.load_data:
        load_data()

    if args.prepare:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        print("Data prepared.")

    if args.train:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.evaluate:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        model = load_model()
        evaluate_model(model, x_test, y_test)

    if args.predict:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        model = load_model()
        print(predict(x_test)[:10])

    if args.save:
        data = load_data()
        x_train, x_test, y_train, y_test = prepare_data(data)
        model = train_model(x_train, y_train)
        save_model(model)
        print("Model trained and saved.")

    if args.load:
        load_model()


if __name__ == "__main__":
    main()
