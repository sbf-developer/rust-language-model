use rand::Rng;
use std::io;

fn main() {
    println!("Welcome to the guess number game!");
    println!("I have chosen a number between 1 and 100.");
    println!("Try to guess it!");

    let secret_number = rand::thread_rng().gen_range(1..=100);

    let mut guess = String::new();
    io::stdin()
        .read_line(&mut guess)
        .expect("Failed to read line");
    let guess: u32 = guess.trim().parse()
        .expect("Please type a number!");
    println!("You guessed: {guess}");
    if guess == secret_number {
        println!("You guessed the number!");
    } else {
        println!("You guessed the wrong number!");
    }
}