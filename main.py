from harvester import (
    harvest_models,
)


# ============================================================
# MODEL LAKE CLI
# ============================================================

def print_header():

    print(
        "\n"
        + "=" * 60
    )

    print(
        "MODEL LAKE"
    )

    print(
        "=" * 60
    )


def print_menu():

    print(
        "\nAvailable modules:\n"
    )

    print(
        "1. Harvest Hugging Face models"
    )

    print(
        "2. Exit"
    )


# ============================================================
# HARVESTER
# ============================================================

def run_harvester():

    print(
        "\nHugging Face Model Harvester"
    )

    value = input(
        "Number of models to harvest "
        "per category [50]: "
    ).strip()


    if value:

        try:

            count = int(
                value
            )


            if count <= 0:

                raise ValueError


        except ValueError:

            print(
                "Invalid number."
            )

            return

    else:

        count = 50


    results = harvest_models(
        models_per_category=count
    )


    print(
        f"\nHarvested "
        f"{len(results)} models."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    while True:

        print_header()

        print_menu()


        choice = input(
            "\nSelect option: "
        ).strip()


        if choice == "1":

            run_harvester()


        elif choice == "2":

            print(
                "\nExiting Model Lake."
            )

            break


        else:

            print(
                "\nInvalid selection."
            )


if __name__ == "__main__":

    main()