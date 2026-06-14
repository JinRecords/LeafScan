import { readFileSync } from 'fs';
import { initializeApp, cert } from 'firebase-admin/app';
import { getAuth } from 'firebase-admin/auth';
import { getDatabase } from 'firebase-admin/database';

const OLD_UID = 'fNQ7R08Y2UOHvaLWpykDrvfydT12';
const NEW_UID = 'demo';

// Initialize Firebase Admin
const serviceAccount = JSON.parse(
  readFileSync(new URL('../service-account.json', import.meta.url), 'utf8')
);

const app = initializeApp({
  credential: cert(serviceAccount),
  databaseURL: 'https://leafscan-f2620-default-rtdb.asia-southeast1.firebasedatabase.app'
});

const auth = getAuth(app);
const db = getDatabase(app);

async function main() {
  console.log(`\n🔄 Changing UID: ${OLD_UID} → ${NEW_UID}\n`);

  // Step 1: Get old user details
  console.log('1️⃣  Fetching old user...');
  let oldUser;
  try {
    oldUser = await auth.getUser(OLD_UID);
    console.log(`   Found: ${oldUser.email}`);
  } catch (err) {
    console.error(`   ❌ Old user not found: ${err.message}`);
    process.exit(1);
  }

  // Step 2: Check if new UID already exists
  console.log(`2️⃣  Checking if UID "${NEW_UID}" already exists...`);
  try {
    const existing = await auth.getUser(NEW_UID);
    console.error(`   ❌ UID "${NEW_UID}" already exists (${existing.email}). Delete it first or choose a different UID.`);
    process.exit(1);
  } catch (err) {
    if (err.code === 'auth/user-not-found') {
      console.log('   ✅ UID is available.');
    } else {
      throw err;
    }
  }

  // Step 3: Backup Realtime Database data BEFORE deleting old user
  console.log('3️⃣  Backing up Realtime Database data...');
  const oldRef = db.ref(`users/${OLD_UID}`);
  const snapshot = await oldRef.get();
  let dbData = null;

  if (snapshot.exists()) {
    dbData = snapshot.val();
    const scanCount = dbData.scans ? Object.keys(dbData.scans).length : 0;
    console.log(`   Found data with ${scanCount} scan(s). Backed up.`);
  } else {
    console.log('   ℹ️  No data found under old UID.');
  }

  // Step 4: Delete old user (to free the email address)
  console.log('4️⃣  Deleting old user (to free email)...');
  await auth.deleteUser(OLD_UID);
  console.log('   ✅ Old user deleted.');

  // Also remove old DB data
  if (dbData) {
    await oldRef.remove();
    console.log('   ✅ Old DB data removed.');
  }

  // Step 5: Create new user with desired UID
  console.log(`5️⃣  Creating new user with UID "${NEW_UID}"...`);
  const createRequest = {
    uid: NEW_UID,
    email: oldUser.email,
    emailVerified: oldUser.emailVerified,
    disabled: oldUser.disabled,
  };
  if (oldUser.displayName) createRequest.displayName = oldUser.displayName;
  if (oldUser.photoURL) createRequest.photoURL = oldUser.photoURL;
  if (oldUser.phoneNumber) createRequest.phoneNumber = oldUser.phoneNumber;

  const newUser = await auth.createUser(createRequest);
  console.log(`   ✅ Created user: ${newUser.uid} (${newUser.email})`);

  // Step 6: Restore Realtime Database data under new UID
  if (dbData) {
    console.log('6️⃣  Restoring DB data under new UID...');
    await db.ref(`users/${NEW_UID}`).set(dbData);
    console.log('   ✅ Data restored.');
  }

  console.log(`\n✅ Done! UID changed from "${OLD_UID}" to "${NEW_UID}".`);
  console.log('⚠️  Note: The user will need to reset their password (or use a sign-in link) since password hashes cannot be transferred via Admin SDK.\n');

  process.exit(0);
}

main().catch(err => {
  console.error('❌ Fatal error:', err);
  process.exit(1);
});
